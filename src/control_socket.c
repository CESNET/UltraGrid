/**
 * @file
 * @author Martin Pulec     <pulec@cesnet.cz>
 */
/*
 * Copyright (c) 2013-2026 CESNET, zájmové sdružení právnických osob
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, is permitted provided that the following conditions
 * are met:
 *
 * 1. Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *
 * 3. Neither the name of CESNET nor the names of its contributors may be
 *    used to endorse or promote products derived from this software without
 *    specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE AUTHORS AND CONTRIBUTORS
 * "AS IS" AND ANY EXPRESSED OR IMPLIED WARRANTIES, INCLUDING,
 * BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY
 * AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO
 * EVENT SHALL THE AUTHORS OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT,
 * INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
 * (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
 * HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR
 * OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE,
 * EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#include "control_socket.h"

#include <assert.h>     // for assert
#include <ctype.h>      // for isspace, isdigit
#include <errno.h>      // for errno, EAFNOSUPPORT
#include <pthread.h>    // for pthread_mutex_lock, pthread_mutex_...
#include <stdint.h>     // for uint32_t
#include <stdio.h>      // for asprintf, snprintf, perror
#include <stdlib.h>     // for atoi, free, malloc, abort, strtoll
#include <string.h>     // for NULL, str[n]casecmp, strlen...
#include <strings.h>    // for strncasecmp, strcasecmp

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <fcntl.h>      // for fcntl, F_SETFL, O_NONBLOCK
#include <sys/select.h> // for FD_ISSET, FD_SET, FD_ZERO, fd_set
#include <sys/socket.h> // for send
#include <sys/types.h>  // for ssize_t
#endif
#include <sys/time.h>              // for timeval, gettimeofday

#include "compat/c23.h" // IWYU pragma: keep
#include "compat/net.h" // for net related
#include "compat/platform_pipe.h"
#include "debug.h" // for LOG_LEVEL_ERROR, MSG, log_msg, LOG...
#include "host.h"
#include "messaging.h"
#include "module.h"
#include "rtp/net_udp.h"     // socket_error
#include "types.h"           // for tx_media_type
#include "utils/color_out.h" // for TBOLD, color_printf
#include "utils/list.h"      // for simple_linked_list, simple_linked_..
#include "utils/macros.h"    // for to_fourcc
#include "utils/net.h"
#include "utils/pthread.h" // for CHK_PTHR, ug_pthread_mutex_init
#include "utils/text.h"    // for color_printf_wrapped
#include "utils/thread.h"
#include "utils/unicode.h" // for wcs_to_mbs_fallb

#define MAGIC to_fourcc('c', 't', 'r', 'l')
#define MAX_CLIENTS 16
#define MOD_NAME "[control_socket] "

#ifdef _WIN32
typedef const char *sso_val_type;
#else
typedef void *sso_val_type;
#endif // defined _WIN32

struct client {
        fd_t fd;
        char buff[1024];
        int buff_len;

        struct client *prev;
        struct client *next;
};

enum connection_type {
        SERVER,
        CLIENT
};

#define MAX_STAT_EVENT_QUEUE 100

typedef struct control_state {
        uint32_t magic;
        struct module mod;
        pthread_t control_thread_id;
        /// @var internal_fd is used for internal communication
        fd_t internal_fd[2];
        int network_port;
        bool loopback_only;
        bool ipv6;
        struct module *root_module;

        pthread_mutex_t stats_lock;

        enum connection_type connection_type;

        fd_t socket_fd;

        bool started;

        pthread_t stat_event_thread_id;
        pthread_cond_t stat_event_cv;
        simple_linked_list *stat_event_queue;

        bool stats_on;
        int audio_channel_report_count;
} control_state;

#define CONTROL_EXIT -1
#define CONTROL_CLOSE_HANDLE -2

static bool parse_msg(char *buffer, int buffer_len, /* out */ char *message, int *new_buffer_len);
static int process_msg(struct control_state *s, fd_t client_fd, char *message, struct client *clients);
static ssize_t write_all(fd_t fd, const void *buf, size_t count);
static void * control_thread(void *args);
static void * stat_event_thread(void *args);
static void send_response(fd_t fd, struct response *resp);
static void control_print_commands();

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

static ssize_t write_all(fd_t fd, const void *buf, size_t count)
{
    const char *p = (const char *) buf;
    size_t rest = count;
    ssize_t w = 0;

        while (rest > 0) {
                errno = 0; // avoid junk errno in MSW - WSA doesn't set it
                if (fd <= 2) {
                        w = write(fd, p, rest);
                } else {
                        w = send(fd, p, rest, MSG_NOSIGNAL);
                        // ENOTSOCK -> s->internal_fd is a pipe ouside Win
                        if (w < 0 && errno == ENOTSOCK) {
                                w = write(fd, p, rest);
                        }
                }
                if (w <= 0) {
                        if (errno == EINTR) {
                                continue;
                        }
                        break;
                }
                p += w;
                rest -= w;
        }

    if (rest > 0)
        return w;
    else
        return count;
}

static void
new_control_message(struct module *m)
{
        control_state *s = (control_state *) m->priv_data;
        if (!s->started) {
                return;
        }
        // just wake up from select
        int ret = write_all(s->internal_fd[1], "noop\r\n", 6);
        if (ret <= 0) {
                MSG(ERROR, "Cannot write to pipe!\n");
        }
}

static void
usage() {
        color_printf(TBOLD("Control Port") " usage:\n");
        color_printf("\t" TBOLD(TRED("--control-port|-n <port>") "[params]")
                     "\n");
        color_printf("\t" TBOLD("--control-port|-n help")
                     "\n");
        color_printf("\nwhere:\n");
        color_printf("\t" TBOLD("server") " - server mode (the default)\n");
        color_printf("\t" TBOLD("client") " - client mode\n");
        color_printf("\t" TBOLD("ipv6") "   - listen on IPv6 (with V6_ONLY=0)\n");
        color_printf("\t" TBOLD("global") " - bind to all addresses instead of loopback\n");
        color_printf("\n");
        color_printf("If port number is not specified, a dynamic one is used.\n");
        color_printf("\n");
        color_printf_wrapped(
            "Listening implicitly on IPv4 loopback. With both :ipv6 and "
            ":global both IPv4 and IPv6 connections are accepted but :ipv6 "
            "alone accepts connections to ::1 only.\n");
}

static bool
parse_control_port(char *config, control_state *s)
{
        char *endptr = nullptr;
        long val = strtol(config, &endptr, 10);
        if (val < 0 || val > 65535) {
                MSG(ERROR, "Wrong port number: %ld!\n", val);
                return false;
        }
        s->network_port = (int) val;
        if (!*endptr) { // nothing more to process
                return true;
        }

        if (*endptr != ':') {
                MSG(ERROR, "Trailing symbols: %s\n", endptr);
                return false;
        }
        config = endptr + 1;
        char *save_ptr = nullptr;
        char *item = nullptr;
        while ((item = strtok_r(config, ":", &save_ptr))) {
                config = nullptr;
                if (!strcmp(item, "0") || !strcmp(item, "1")) {
                        MSG(WARNING, "Deprecated - use 'server' or 'client' "
                                     "instead of '0' and '1'\n");
                }
                if (!strcmp(item, "0") || IS_PREFIX_WO_VAL(item, "server")) {
                        s->connection_type = SERVER;
                } else if (!strcmp(item, "1") ||
                           IS_PREFIX_WO_VAL(item, "client")) {
                        s->connection_type = CLIENT;
                } else if (!strcasecmp(item, "ipv6")) {
                        s->ipv6 = true;
                } else if (IS_PREFIX_WO_VAL(item, "global")) {
                        s->loopback_only = false;
                } else {
                        MSG(ERROR, "Unknown option: %s\n", item);
                        return false;
                }
        }
        return true;
}

/* setting address to in6addr_any allows connections to be established
 * from both IPv4 and IPv6 hosts. This behavior can be modified
 * using the IPPROTO_IPV6 level socket option IPV6_V6ONLY if required.*/
static void
set_bind_address(bool ipv6, uint16_t network_port, bool loopback_only,
                 struct sockaddr_storage *ss, socklen_t *s_len)
{
        if (ipv6) {
                struct sockaddr_in6 *s_in6 = (void *) ss;
                s_in6->sin6_family         = AF_INET6;
                s_in6->sin6_addr =
                    loopback_only ? in6addr_loopback : in6addr_any;
                s_in6->sin6_port = htons(network_port);
                *s_len           = sizeof *s_in6;
        } else {
                struct sockaddr_in *s_in = (void *) ss;
                s_in->sin_family         = AF_INET;
                s_in->sin_addr.s_addr =
                    htonl(loopback_only ? INADDR_LOOPBACK : INADDR_ANY);
                s_in->sin_port           = htons(network_port);
                *s_len                   = sizeof *s_in;
        }
}

/// macOS < 11 compat - doesn't define MSG_NOSIGNAL so set to 0 and has no
/// effect as a flag for send() - use the sockopt instead
static void
set_macos_nosigpipe_compat(fd_t fd)
{
#if defined SO_NOSIGPIPE && !MSG_NOSIGNAL
        int val = 1;
        int rc  = setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE,
                         (sso_val_type) &val, sizeof(val));
        if (rc != 0) {
                socket_error("Control socket - setsockopt SO_NOSIGPIPE");
        }
#else
        (void) fd;
#endif
}

ADD_TO_PARAM("control-accept-global", "* control-accept-global\n"
                "  [DEPRECATED] Open control socket to public network.\n");
ADD_TO_PARAM("control-report-audio-ch-count", "* control-report-audio-ch-count=<count>\n"
                "  The number of channels reported over control port.\n");

int
control_init(const char *config, struct control_state **state,
             struct module *root_module)
{
#define HANDLE_ERROR                                                           \
        control_done(s);                                                       \
        return -EXIT_FAIL_CONTROL_SOCK;

        if (!strcmp(config, "help")) {
                usage();
                return 1;
        }

        control_state *s = calloc(1, sizeof *s);
        s->magic = MAGIC;
        s->loopback_only = true;
        ug_pthread_mutex_init(&s->stats_lock);
        s->socket_fd = INVALID_SOCKET;
        pthread_cond_init(&s->stat_event_cv, nullptr);
        s->stat_event_queue = simple_linked_list_init();
        s->audio_channel_report_count = 16;
        s->root_module = root_module;

        module_init_default(&s->mod);
        s->mod.cls = MODULE_CLASS_CONTROL;
        s->mod.new_message = new_control_message;
        s->mod.priv_data = s;

        char *tmp = strdup(config);
        bool  parsed = parse_control_port(tmp, s);
        free(tmp);
        if (!parsed) {
                control_done(s);
                return -EXIT_FAIL_USAGE;
        }

        // handle deprecated param (remove then)
        if (get_commandline_param("control-accept-global")) {
                MSG(WARNING, "param control-accept-global deprecated, use "
                             "'--control-port <port>:global[:ipv6]' instead "
                             "(port may be 0)...\n");
                s->loopback_only = false;
                if (s->connection_type == SERVER) {
                        s->ipv6 = true;
                }
        }

        if(s->connection_type == SERVER) {
                const int sock_domain = s->ipv6 ? AF_INET6 : AF_INET;
                s->socket_fd          = socket(sock_domain, SOCK_STREAM, 0);
                if (s->socket_fd == INVALID_SOCKET) {
                        socket_error("Control socket - socket");
                        HANDLE_ERROR
                }
                int val = 1;
                int rc;
                rc = setsockopt(s->socket_fd, SOL_SOCKET, SO_REUSEADDR,
                                (sso_val_type) &val, sizeof(val));
                if (rc != 0) {
                        socket_error("Control socket - setsockopt SO_REUSEADDR");
                }

                set_macos_nosigpipe_compat(s->socket_fd);

                if (s->ipv6) {
                        int ipv6only = 0;
                        if (setsockopt(s->socket_fd, IPPROTO_IPV6, IPV6_V6ONLY,
                                       (char *) &ipv6only,
                                       sizeof(ipv6only)) != 0) {
                                socket_error("setsockopt IPV6_V6ONLY");
                        }
                }

                struct sockaddr_storage ss = { 0 };
                socklen_t s_len = 0;
                set_bind_address(s->ipv6, s->network_port, s->loopback_only,
                                 &ss, &s_len);
                rc = bind(s->socket_fd, (const struct sockaddr *) &ss, s_len);
                if (rc != 0) {
                        socket_error("Control socket - bind");
                        HANDLE_ERROR
                } else {
                        rc = listen(s->socket_fd, MAX_CLIENTS);
                        if (rc != 0) {
                                socket_error("Control socket - listen");
                                HANDLE_ERROR
                        }
                }
        } else {
                if (s->ipv6) {
                        log_msg(LOG_LEVEL_ERROR, "Control socket: IPv6 unimplemented in client mode!\n");
                        HANDLE_ERROR
                }
                s->socket_fd = socket(AF_INET, SOCK_STREAM, 0);
                assert(s->socket_fd != INVALID_SOCKET);
                struct addrinfo hints, *res, *res0;
                int err;

                memset(&hints, 0, sizeof(hints));
                hints.ai_family = AF_INET;
                hints.ai_socktype = SOCK_STREAM;
                char port_str[10];
                snprintf(port_str, 10, "%d", s->network_port);
                err = getaddrinfo("127.0.0.1", port_str, &hints, &res0);

                if(err) {
                        MSG(ERROR, "Unable to get address: %s\n", gai_strerror(err));
                        HANDLE_ERROR
                }
                bool connected = false;

                for (res = res0; res; res = res->ai_next) {
                    if(connect(s->socket_fd, res->ai_addr, res->ai_addrlen) == -1) {
                        continue;
                    }
                    connected = true;
                    break; /* okay we got one */
                }

                freeaddrinfo(res0);

                if(!connected) {
                        MSG(ERROR, "Unable to connect to localhost:%d\n", s->network_port);
                        HANDLE_ERROR
                }

                set_macos_nosigpipe_compat(s->socket_fd);
        }


        module_register(&s->mod, root_module);

        const char *val = get_commandline_param("control-report-audio-ch-count");
        if (val) {
                s->audio_channel_report_count = strtoll(val, NULL, 0);
        }

        *state = s;
        return 0;
}

void control_start(struct control_state *s)
{
        if (s == NULL) {
                return;
        }

        platform_pipe_init(s->internal_fd);

        CHK_PTHR(pthread_create(&s->control_thread_id, nullptr, control_thread, s));
        CHK_PTHR(pthread_create(&s->stat_event_thread_id, nullptr,
                                stat_event_thread, s));

        /* @todo this should be perhaps at most LOG_LEVEL_VERBOSE
         * not to advertise it to users much as control socket is
         * mainly internal... but GUI is currently using that */
        log_msg(LOG_LEVEL_INFO, "Control socket listening on port %d\n",
                        socket_get_recv_port(s->socket_fd));
        s->started = true;
}

#define prefix_matches(x,y) strncasecmp(x, y, strlen(y)) == 0
#define suffix(x,y) x + strlen(y)
#define is_internal_port(x) (x == s->internal_fd[0])

static struct response *
process_audio_message(struct module *root_module, const char *cmd)
{
        char path[STR_LEN];

        if (strcmp(cmd, "mute") == 0 || strstr(cmd, "-receiver") != nullptr) {
                strncpy(path, "audio.receiver", sizeof path);
                struct msg_receiver *msg =
                    (void *) new_message(sizeof(struct msg_receiver));
                if (strcmp(cmd, "mute") == 0) {
                        msg->type = RECEIVER_MSG_MUTE_TOGGLE;
                } else if (prefix_matches(cmd, "mute-")) {
                        msg->type = RECEIVER_MSG_MUTE;
                } else if (prefix_matches(cmd, "unmute-")) {
                        msg->type = RECEIVER_MSG_UNMUTE;
                } else {
                        free_message((struct message *) msg, nullptr);
                        return new_response(RESPONSE_BAD_REQUEST,
                                            "malformed audio recv mute msg");
                }
                return send_message(root_module, path, (struct message *) msg);
        }
        if (strstr(cmd, "-sender") != nullptr) {
                set_message_path(path, sizeof path, path_audio_send_module);
                struct msg_audio_sender *msg =
                    (void *) new_message(sizeof(struct msg_audio_sender));
                if (prefix_matches(cmd, "mute-")) {
                        msg->type = AUDIO_SENDER_MSG_MUTE;
                } else if (prefix_matches(cmd, "unmute-")) {
                        msg->type = AUDIO_SENDER_MSG_UNMUTE;
                } else {
                        free_message((struct message *) msg, nullptr);
                        return new_response(RESPONSE_BAD_REQUEST,
                                            "malformed audio send mute msg");
                }
                return send_message(root_module, path, (struct message *) msg);
        }
        if (prefix_matches(cmd, "volume ")) {
                strncpy(path, "audio.receiver", sizeof path);
                struct msg_receiver *msg =
                    (void *) new_message(sizeof(struct msg_receiver));
                const char *dir = suffix(cmd, "volume ");
                if (strcmp(dir, "up") == 0) {
                        msg->type = RECEIVER_MSG_INCREASE_VOLUME;
                } else if (strcmp(dir, "down") == 0) {
                        msg->type = RECEIVER_MSG_DECREASE_VOLUME;
                } else {
                        free_message((struct message *) msg, nullptr);
                        return new_response(RESPONSE_BAD_REQUEST, nullptr);
                }
                return send_message(root_module, path, (struct message *) msg);
        }
        return new_response(RESPONSE_BAD_REQUEST, "unexpected audio msg");
}

static struct response *
handle_removed_feature(char *message)
{
        char *space = strchr(message, ' ');
        if (space != nullptr) {
                *space = '\0';
        }
        char *msg = nullptr;
        int rc = asprintf(
            &msg, "%s has been removed. Let us know if you use this feature. ",
            message);
        if (rc != -1) {
                bug_msg(LOG_LEVEL_ERROR, "%s", msg);
        } else {
                perror("");
                msg = nullptr;
        }
        struct response *resp = new_response(RESPONSE_BAD_REQUEST, msg);
        free(msg);
        return resp;
}

/**
  * @retval -1 exit thread
  * @retval -2 close handle
  */
static int process_msg(struct control_state *s, fd_t client_fd, char *message, struct client *clients)
{
        int ret = 0;
        struct response *resp = NULL;
        char path[1024] = ""; // path for msg receiver (usually video)
        char path_audio[1024] = ""; // auxiliary buffer used when we need to signalize both audio
                                    // and video
        char buf[1048];

        if(prefix_matches(message, "port ")) {
                message = suffix(message, "port ");
                if (isdigit(message[0])) { // index is a number
                        snprintf(path, 1024, "%s[%d]", module_class_name(MODULE_CLASS_PORT), atoi(message));
                        while(isdigit(*message))
                                message++;
                        while(isspace(*message))
                                message++;
                } else { // index is a name
                        char *port_id_name = message;
                        while (!isspace(message[0]) && message[0] != '\0')
                                message++;
                        if (message[0] != '\0') {
                                message[0] = '\0';
                                message++;
                        }
                        snprintf(path, 1024, "%s[%s]", module_class_name(MODULE_CLASS_PORT), port_id_name);
                        while (isspace(message[0]) && message[0] != '\0')
                                message++;
                }

                /* "port n compress" messages get forwarded to
                 * port[n].sender.compress, but that is wrong, because frames
                 * are now compressed before they are passed to the sender
                 * (sender compression is now always set to "none").
                 */
                if (prefix_matches(message, "compress ")){
                    log_msg(LOG_LEVEL_ERROR, "\"port n compress\" was deprecated. Use \"port[n] compress\" instead\n");
                    return ret;
                }
        }

        if(strcasecmp(message, "quit") == 0) {
                return CONTROL_EXIT;
        } else if (strcasecmp(message, "exit") == 0) {
                exit_uv(0);
                resp = new_response(RESPONSE_OK, NULL);
        } else if (strcasecmp(message, "help") == 0) {
                control_print_commands();
                return ret;
        } else if (strcasecmp(message, "noop") == 0) {
                return ret;
        } else if (prefix_matches(message, "stats ") || prefix_matches(message, "event ")) {
                if (is_internal_port(client_fd)) {
                        struct client *cur = clients;
                        char *new_msg = NULL;

                        while (cur) {
                                if(is_internal_port(cur->fd)) { // skip local FD
                                        cur = cur->next;
                                        continue;
                                }
                                if (!new_msg) {
                                        // append <CR><LF> again
                                        new_msg = (char *) malloc(strlen(message) + 1 + 2);
                                        strcpy(new_msg, message);
                                        new_msg[strlen(message)] = '\r';
                                        new_msg[strlen(message) + 1] = '\n';
                                        new_msg[strlen(message) + 2] = '\0';
                                }

                                int ret = write_all(cur->fd, new_msg, strlen(new_msg));
                                if (ret != (int) strlen(new_msg)) {
                                        log_msg(LOG_LEVEL_WARNING, "Cannot write stats/event!\n");
                                }
                                cur = cur->next;
                        }
                        free(new_msg);
                        return ret;
                } else if (prefix_matches(message, "stats ")) {
                        const char *toggle = suffix(message, "stats ");
                        if (strcasecmp(toggle, "on") == 0) {
                                s->stats_on = true;
                                resp = new_response(RESPONSE_OK, NULL);
                        } else if (strcasecmp(toggle, "off") == 0) {
                                s->stats_on = false;
                                resp = new_response(RESPONSE_OK, NULL);
                        } else {
                                resp = new_response(RESPONSE_BAD_REQUEST, NULL);
                        }
                }
        } else if (prefix_matches(message, "sender-port ")) {
                struct msg_sender *msg = (struct msg_sender *)
                        new_message(sizeof(struct msg_sender));
                struct msg_sender *msg_audio = (struct msg_sender *)
                        new_message(sizeof(struct msg_sender));
                char *port_str = suffix(message, "sender-port ");

                msg->type = SENDER_MSG_CHANGE_PORT;
                msg_audio->type = SENDER_MSG_CHANGE_PORT;

                if (strchr(port_str, ':')) {
                        char *save_ptr, *item;
                        item = strtok_r(port_str, ":", &save_ptr);
                        msg->rx_port = atoi(item);
                        item = strtok_r(NULL, ":", &save_ptr);
                        msg->tx_port = atoi(item);

                        item = strtok_r(NULL, ":", &save_ptr);
                        if (item) {
                                char *item2 = strtok_r(NULL, ":", &save_ptr);
                                if (item2) { // change only if both RX and TX given
                                        msg_audio->rx_port = atoi(item);
                                        msg_audio->tx_port = atoi(item2);
                                } else {
                                        log_msg(LOG_LEVEL_ERROR, "Not changing audio port!\n");
                                }
                        }
                } else {
                        msg->tx_port = atoi(port_str);
                }

                if (msg_audio->rx_port == 0) {
                        msg_audio->rx_port = msg->rx_port ? msg->rx_port + 2 : 0;
                }

                if (msg_audio->tx_port == 0) {
                        msg_audio->tx_port = msg->tx_port + 2;
                }

                memcpy(path_audio, path, sizeof(path_audio));
                append_message_path(path, sizeof(path), path_sender_video);
                append_message_path(path_audio, sizeof(path_audio), path_sender_audio);

                resp =
                        send_message(s->root_module, path, (struct message *) msg);
                struct response *resp_audio =
                        send_message(s->root_module, path_audio, (struct message *) msg_audio);
                free_response(resp_audio);
        } else if(prefix_matches(message, "receiver ") || prefix_matches(message, "play") ||
                        prefix_matches(message, "pause")) {
                struct msg_sender *msg =
                        (struct msg_sender *)
                        new_message(sizeof(struct msg_sender));
                if(prefix_matches(message, "receiver ")) {
                        strncpy(msg->receiver, suffix(message, "receiver "), sizeof(msg->receiver) - 1);
                        msg->type = SENDER_MSG_CHANGE_RECEIVER;
                } else {
                        abort();
                }

                struct msg_sender *msg_audio = (struct msg_sender *) malloc(sizeof(struct msg_sender));
                memcpy(msg_audio, msg, sizeof(struct msg_sender));

                memcpy(path_audio, path, sizeof(path_audio));
                append_message_path(path, sizeof(path), path_sender_video);
                append_message_path(path_audio, sizeof(path_audio), path_sender_audio);

                resp =
                        send_message(s->root_module, path, (struct message *) msg);
                struct response *resp_audio =
                        send_message(s->root_module, path_audio, (struct message *) msg_audio);
                free_response(resp_audio);
        } else if (prefix_matches(message, "receiver-port ") ||
                   prefix_matches(message, "reset-ssrc")) {
                resp = handle_removed_feature(message);
        } else if(prefix_matches(message, "fec ")) {
                struct msg_universal *msg = (void *) new_message(sizeof(struct msg_universal));
                char *fec = suffix(message, "fec ");
                enum tx_media_type media_type = { 0 };
                strncpy(msg->text, MSG_UNIVERSAL_TAG_TX "fec ", sizeof(msg->text) - 1);

                if(strncasecmp(fec, "audio ", 6) == 0) {
                        media_type = TX_MEDIA_AUDIO;
                        strncat(msg->text, fec + 6, sizeof(msg->text) - strlen(msg->text) - 1);
                } else if(strncasecmp(fec, "video ", 6) == 0) {
                        media_type = TX_MEDIA_VIDEO;
                        strncat(msg->text, fec + 6, sizeof(msg->text) - strlen(msg->text) - 1);
                } else {
                        resp = new_response(RESPONSE_NOT_FOUND, "unknown media type");
                        free(msg);
                        msg = nullptr;
                }

                if (msg) {
                        append_message_path(path, sizeof path,
                                            media_type == TX_MEDIA_AUDIO
                                                ? path_sender_audio
                                                : path_sender_video);
                        const enum module_class tx_suffix[] = {
                                MODULE_CLASS_TX, MODULE_CLASS_NONE
                        };
                        append_message_path(path, sizeof path, tx_suffix);
                        resp = send_message(s->root_module, path, (struct message *) msg);
                }
        } else if(prefix_matches(message, "compress ")) {
                struct msg_change_compress_data *msg =
                        (struct msg_change_compress_data *)
                        new_message(sizeof(struct msg_change_compress_data));
                char *compress = suffix(message, "compress ");

                if(prefix_matches(compress, "param ")) {
                        compress = suffix(compress, "param ");
                        msg->what = CHANGE_PARAMS;
                } else {
                        msg->what = CHANGE_COMPRESS;
                }
                strncpy(msg->config_string, compress, sizeof(msg->config_string) - 1);

                if(!resp) {
                        append_message_path(path, sizeof(path), path_sender_video);
                        const enum module_class compress_suffix[] = { MODULE_CLASS_TX, MODULE_CLASS_NONE };
                        append_message_path(path, sizeof(path), compress_suffix);
                        resp = send_message(s->root_module, path, (struct message *) msg);
                }
        } else if (prefix_matches(message, "volume ") ||
                   prefix_matches(message, "mute") ||
                   prefix_matches(message, "unmute")) {
                resp = process_audio_message(s->root_module, message);
        } else if (prefix_matches(message, "av-delay ")) {
                int val = atoi(suffix(message, "av-delay "));
                set_audio_delay(val);
                resp = new_response(RESPONSE_OK, NULL);
        } else if (prefix_matches(message, "postprocess ")) {
                strncpy(path, "display", sizeof path);
                struct msg_universal *msg = (struct msg_universal *) new_message(sizeof(struct msg_universal));
                strncpy(msg->text, message, sizeof msg->text - 1);
                msg->text[sizeof msg->text - 1] = '\0';
                resp = send_message(s->root_module, path, (struct message *) msg);
        } else if(strcasecmp(message, "bye") == 0) {
                ret = CONTROL_CLOSE_HANDLE;
                resp = new_response(RESPONSE_OK, NULL);
        } else if(strcmp(message, "dump-tree") == 0) {
                dump_tree(s->root_module, 0);
                resp = new_response(RESPONSE_OK, NULL);
        } else { // assume message in format "path message"
                struct msg_universal *msg = (struct msg_universal *)
                        new_message(sizeof(struct msg_universal));

                if (strchr(message, ' ')) {
                        memcpy(path, message, strchr(message, ' ') - message);
                        strncpy(msg->text, strchr(message, ' ') + 1, sizeof(path) - 1);
                } else {
                        strncpy(path, message, sizeof(path) - 1); // empty message ??
                }

                resp = send_message(s->root_module, path, (struct message *) msg);
        }

        if(!resp) {
                MSG(ERROR, "No response received!\n");
                snprintf(buf, sizeof(buf), "(unknown path: %s)", path);
                resp = new_response(RESPONSE_INT_SERV_ERR, buf);
        }
        send_response(client_fd, resp);

        return ret;
}

static void send_response(fd_t fd, struct response *resp)
{
        char buffer[1024];

        snprintf(buffer, sizeof(buffer) - 2, "%d %s", response_get_status(resp),
                        response_status_to_text(response_get_status(resp)));

        if (response_get_text(resp)) {
                strncat(buffer, " ", sizeof(buffer) - strlen(buffer) - 1 - 2);
                strncat(buffer, response_get_text(resp), sizeof(buffer) - strlen(buffer) - 1 - 2);
        }
        strcat(buffer, "\r\n");

        ssize_t ret = write_all(fd, buffer, strlen(buffer));
        if (ret < 0) {
                socket_error("Unable to write response");
        }

        free_response(resp);
}

static bool parse_msg(char *buffer, int buffer_len, /* out */ char *message, int *new_buffer_len)
{
        bool ret = false;
        int i = 0;

        while (i < buffer_len) {
                if(buffer[i] == '\0' || buffer[i] == '\n' || buffer[i] == '\r') {
                        ++i;
                } else {
                        break;
                }
        }

        int start = i;

        for( ; i < buffer_len; ++i) {
                if(buffer[i] == '\0' || buffer[i] == '\n' || buffer[i] == '\r') {
                        memcpy(message, buffer + start, i - start);
                        message[i - start] = '\0';
                        ret = true;
                        break;
                }
        }

        if(ret) {
                memmove(buffer, buffer + i, buffer_len - i);
                *new_buffer_len = buffer_len - i;
        }

        return ret;
}

/**
 * prepends itself at the head of the list
 */
static struct client *add_client(struct client *clients, fd_t fd) {
        struct client *new_client = (struct client *)
                malloc(sizeof(struct client));
        new_client->fd = fd;
        new_client->prev = NULL;
        new_client->next = clients;
        if (new_client->next) {
                new_client->next->prev = new_client;
        }
        new_client->buff_len = 0;

        return new_client;
}

static void process_messages(struct control_state *s)
{
        struct message *msg;
        while((msg = check_message(&s->mod))) {
		struct msg_universal *m = (struct msg_universal *) msg;
		if (strcmp(m->text, "get_port") == 0) {
                        struct response *r;
                        uint16_t port = socket_get_recv_port(s->socket_fd);
                        if (port) {
                                char port_info[100];
                                snprintf_ch(port_info, "%hu (IPv%c, %s)", port,
                                            s->ipv6 ? '6' : '4',
                                            s->loopback_only ? "loopback"
                                                             : "global");
                                r = new_response(RESPONSE_OK, port_info);
                        } else {
                                r = new_response(RESPONSE_INT_SERV_ERR, "get_recv_port");
                        }
                        free_message(msg, r);
                } else if (strstr(m->text, "execute ") == m->text) {
                        process_msg(s, 1, m->text + strlen("execute "), nullptr);
                        free_message(msg, new_response(RESPONSE_OK, nullptr));
                } else {
                        log_msg(LOG_LEVEL_WARNING, "[control] Unrecognized command: %s\n", m->text);
                        free_message(msg, new_response(RESPONSE_NOT_IMPL, NULL));
                        continue;
		}
        }
}

static void set_socket_nonblock(fd_t fd) {
#ifdef _WIN32
    unsigned long ul;
    ioctlsocket(fd, FIONBIO, &ul);
#else
    if (fcntl(fd, F_SETFL, O_NONBLOCK) == -1) {
            perror("fcntl");
    }
#endif
}

static void * control_thread(void *args)
{
        set_thread_name(__func__);
        struct control_state *s = (struct control_state *) args;
        struct client *clients = NULL;

        assert(s->socket_fd != INVALID_SOCKET);
        assert(s->internal_fd[0] != INVALID_SOCKET);

        if(s->connection_type == CLIENT) {
                clients = add_client(clients, s->socket_fd);
        }
        struct sockaddr_storage client_addr;
        socklen_t len = sizeof client_addr;

        errno = 0;

        clients = add_client(clients, s->internal_fd[0]);

        bool should_exit = false;

        struct timeval last_report_sent;
        const int report_interval_sec = 5;
        gettimeofday(&last_report_sent, NULL);

        while(!should_exit) {
                process_messages(s);

                fd_t max_fd = 0;
                fd_set fds;
                FD_ZERO(&fds);
                if (s->connection_type == SERVER) {
                        FD_SET(s->socket_fd, &fds);
                        max_fd = s->socket_fd + 1;
                }

                struct client *cur = clients;

                while(cur) {
                        FD_SET(cur->fd, &fds);
                        if(cur->fd + 1 > max_fd) {
                                max_fd = cur->fd + 1;
                        }
                        cur = cur->next;
                }

                struct timeval timeout;
                timeout.tv_sec = report_interval_sec;
                timeout.tv_usec = 0;

                struct timeval *timeout_ptr = NULL;
                if(clients->next != NULL) { // some remote client
                        timeout_ptr = &timeout;
                }

                int rc;

                if ((rc = select(max_fd, &fds, NULL, NULL, timeout_ptr)) >= 1) {
                        if(s->connection_type == SERVER && FD_ISSET(s->socket_fd, &fds)) {
                                fd_t fd = accept(s->socket_fd, (struct sockaddr *) &client_addr, &len);
                                if (fd == INVALID_SOCKET) {
                                        socket_error("[control socket] accept");
                                        continue;
                                }

                                // all remote sockets are written sequentially so
                                // we don't want to block if one gets stuck
                                set_socket_nonblock(fd);

                                // add to list
                                clients = add_client(clients, fd);
                        }

                        struct client *cur = clients;

                        while(cur) {
                                if(FD_ISSET(cur->fd, &fds)) {
                                        ssize_t ret = PLATFORM_PIPE_READ(cur->fd, cur->buff + cur->buff_len,
                                                        sizeof(cur->buff) - cur->buff_len);
                                        if(ret == -1) {
                                                MSG(ERROR, "Error reading socket, closing!!!\n");
                                        }
                                        if(ret <= 0) {
                                                struct client *next;
                                                CLOSESOCKET(cur->fd);
                                                if (cur->prev) {
                                                        cur->prev->next = cur->next;
                                                } else {
                                                        clients = cur->next;
                                                }
                                                if (cur->next) {
                                                        cur->next->prev = cur->prev;
                                                }
                                                next = cur->next;
                                                free(cur);
                                                cur = next;
                                                continue;
                                        }
                                        cur->buff_len += ret;
                                }
                                cur = cur->next;
                        }
                } else if (rc < 0) {
                        socket_error("[control socket] select");
                }

                cur = clients;
                while(cur) {
                        char msg[sizeof(cur->buff) + 1];
                        int cur_buffer_len;
                        while(parse_msg(cur->buff, cur->buff_len, msg, &cur_buffer_len)) {
                                cur->buff_len = cur_buffer_len;
                                int ret = process_msg(s, cur->fd, msg, clients);
                                if(ret == CONTROL_EXIT && is_internal_port(cur->fd)) {
                                        should_exit = true;
                                } else if(ret == CONTROL_CLOSE_HANDLE) {
                                        shutdown(cur->fd, SHUT_RDWR);
                                }
                        }
                        if(cur->buff_len == sizeof(cur->buff)) {
                                MSG(ERROR, "Socket buffer full and no "
                                           "delimited message. Discarding.\n");
                                cur->buff_len = 0;
                        }

                        cur = cur->next;
                }
        }

        // notify clients about exit
        struct client *cur = clients;
        while(cur) {
                struct client *tmp = cur;
                if (!is_internal_port(cur->fd)) {
                        const char *msg = "event exit\r\n";
                        write_all(cur->fd, msg, strlen(msg));
                }
                CLOSESOCKET(cur->fd);
                cur = cur->next;
                free(tmp);
        }
        // in client mode, s->socket_fd has been at the same time one (and the
        // only) client so closed by the above, set to INVALID for not to close
        // 2nd time in _done
        if (s->connection_type == CLIENT) {
                s->socket_fd = INVALID_SOCKET;
        }

        platform_pipe_close(s->internal_fd[0]);

        return NULL;
}

static void *stat_event_thread(void *args)
{
        set_thread_name(__func__);
        struct control_state *s = (struct control_state *) args;

        while (1) {
                char *line = nullptr;
                CHK_PTHR(pthread_mutex_lock(&s->stats_lock));
                {
                        while(simple_linked_list_size(s->stat_event_queue) == 0) {
                                CHK_PTHR(pthread_cond_wait(&s->stat_event_cv,
                                                           &s->stats_lock));
                        }
                        line = simple_linked_list_pop(s->stat_event_queue);
                }
                CHK_PTHR(pthread_mutex_unlock(&s->stats_lock));

                if (!line) { // poison pill
                        break;
                }

                int ret = write_all(s->internal_fd[1], line, strlen(line));
                free(line);
                if (ret <= 0) {
                        MSG(ERROR, "Cannot write stat line!\n");
                }
        }

        return NULL;
}

void control_done(struct control_state *s)
{
        if(!s) {
                return;
        }
        assert(s->magic == MAGIC);

        if(s->started) {
                CHK_PTHR(pthread_mutex_lock(&s->stats_lock));
                {
                        simple_linked_list_append(s->stat_event_queue, nullptr);
                }
                CHK_PTHR(pthread_mutex_unlock(&s->stats_lock));

                CHK_PTHR(pthread_cond_signal(&s->stat_event_cv));
                CHK_PTHR(pthread_join(s->stat_event_thread_id, nullptr));

                int ret = write_all(s->internal_fd[1], "quit\r\n", 6);
                if (ret > 0) {
                        CHK_PTHR(pthread_join(s->control_thread_id, nullptr));
                        platform_pipe_close(s->internal_fd[1]);
                } else {
                        MSG(ERROR, "Cannot exit control thread!\n");
                }
        }
        if (s->socket_fd != INVALID_SOCKET) {
                CLOSESOCKET(s->socket_fd);
        }

        module_done(&s->mod);
        CHK_PTHR(pthread_mutex_destroy(&s->stats_lock));
        CHK_PTHR(pthread_cond_destroy(&s->stat_event_cv));
        simple_linked_list_destroy(s->stat_event_queue);
        free(s);
}

static void
control_report_stats_event(struct control_state *s, const char *prefix, const char *suffix)
{
        assert(s->magic == MAGIC);
        char *report_line = nullptr;
        if (asprintf(&report_line, "%s %s\r\n", prefix, suffix) == -1) {
                perror(__func__);
                return;
        }

        CHK_PTHR(pthread_mutex_lock(&s->stats_lock));
        {
                if (!simple_linked_list_append_if_less(s->stat_event_queue,
                                                       report_line,
                                                       MAX_STAT_EVENT_QUEUE)) {
                        MSG(WARNING,
                            "Cannot write stats/event - queue full!!!\n");
                        free(report_line);
                }
        }
        CHK_PTHR(pthread_mutex_unlock(&s->stats_lock));

        CHK_PTHR(pthread_cond_signal(&s->stat_event_cv));
}

void
control_report_stats(struct control_state *s, const char *stat_line)
{
        if (s && s->stats_on) {
                control_report_stats_event(s, "stats", stat_line);
        }
}

void
control_report_event(struct control_state *s, const char *event_line)
{
        if (s) {
                control_report_stats_event(s, "event", event_line);
        }
}

bool control_stats_enabled(struct control_state *s)
{
        return s && s->stats_on;
}

int control_audio_ch_report_count(struct control_state *state){
        return state ? state->audio_channel_report_count : 0;
}

/**
 * finds control socket state from module hierarchy
 *
 * @param mod module in the tree (doesn't need to be root), may be nullptr (nullptr is returned then)
 * @returns found state; nullptr if state not found (or mod=0)
 */
struct control_state *
get_control_state(struct module *mod)
{
        if (mod == nullptr) {
                return nullptr;
        }
        struct module *control_mod =
            get_module(get_root_module(mod), "control");
        if (control_mod == nullptr) {
                return nullptr;
        }
        return (struct control_state *) control_mod->priv_data;
}

static void control_print_commands() {
        char fn1_flbk[128] = "[1]";
        const char *footn1 = wcs_to_mbs_fallb(W_SUPERSCRIPT_ONE, fn1_flbk);
        color_printf("Control internal commands:\n"
                        TBOLD("\texit") "\n"
                        TBOLD("\tpause") "\n"
                        TBOLD("\tplay") "\n"
                        TBOLD("\treciever {pause|play}") "\n"
                        TBOLD("\tsender-port <XY>") "\n"
                        TBOLD("\tfec {audio|video} <fec-string>") "\n"
                        TBOLD("\tcompress <new-compress>") "\n"
                        TBOLD("\tcompress param <new-compress-param>") "\n"
                        TBOLD("\tvolume {up|down}") " %s\n"
                        TBOLD("\tav-delay <ms>") " %s\n"
                        TBOLD("\tmute") " - toggles receiver mute\n"
                        TBOLD("\t[un]mute-{receiver,sender}")
                                " - (un)mutes audio sender or receiver\n"
                        TBOLD("\tpostprocess <new_postprocess> | flush") "\n"
                        TBOLD("\tdump-tree")"\n", footn1, footn1);
        color_printf("\nOther commands can be issued directly to individual "
                        "modules (see \"" TBOLD("dump-tree") "\"), eg.:\n"
                        "\t" TBOLD("capture.filter mirror") "\n"
                        "\nSometimes those modules support help (eg. \"" TBOLD("capture.filter help") "\")\n\n");
        color_printf(TBOLD("%s")
                     " audio commands applying to receiver\n\n",
                     footn1);
}
