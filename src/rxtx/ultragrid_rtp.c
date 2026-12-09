/*
 * FILE:    rxtx/ultragrid_rtp.c
 * AUTHORS: Colin Perkins    <csp@csperkins.org>
 *          Ladan Gharai     <ladan@isi.edu>
 *          Martin Benes     <martinbenesh@gmail.com>
 *          Lukas Hejtmanek  <xhejtman@ics.muni.cz>
 *          Petr Holub       <hopet@ics.muni.cz>
 *          Milos Liska      <xliska@fi.muni.cz>
 *          Jiri Matela      <matela@ics.muni.cz>
 *          Dalibor Matura   <255899@mail.muni.cz>
 *          Ian Wesley-Smith <iwsmith@cct.lsu.edu>
 *          David Cassany    <david.cassany@i2cat.net>
 *          Ignacio Contreras <ignacio.contreras@i2cat.net>
 *          Gerard Castillo  <gerard.castillo@i2cat.net>
 *
 * Copyright (c) 2001-2004 University of Southern California
 * Copyright (c) 2003-2004 University of Glasgow
 * Copyright (c) 2013-2014 Fundació i2CAT, Internet I Innovació Digital a Catalunya
 * Copyright (c) 2005-2026 CESNET, zájmové sdružení právnických osob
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
 * 3. All advertising materials mentioning features or use of this software
 *    must display the following acknowledgement:
 *
 *      This product includes software developed by the University of Southern
 *      California Information Sciences Institute. This product also includes
 *      software developed by CESNET, zájmové sdružení právnických osob.
 *
 * 4. Neither the name of the University nor of the Institute may be used
 *    to endorse or promote products derived from this software without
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
 *
 */

#include "rxtx/ultragrid_rtp.h"

#include <assert.h>  // for assert
#include <stdatomic.h>
#include <pthread.h> // for pthread_mutex_lock, pthread_mutex...
#include <stdint.h>  // for uint32_t
#include <stdio.h>   // for fprintf, stderr
#include <stdlib.h>  // for free, calloc
#include <string.h>  // for strcmp
// IWYU pragma: no_include <sys/time.h> # via tv.h

#include "audio/types.h"       // for audio_frame2_delete
#include "compat/c23.h"        // IWYU pragma: keep
#include "debug.h"
#include "host.h"
#include "lib_common.h"
#include "messaging.h"
#include "pdb.h"
#include "rtp/audio_decoders.h" // for decode_audio_frame
#include "rtp/fec.h"            // for fec
#include "rtp/pbuf.h"
#include "rtp/rtp.h"
#include "rtp/video_decoders.h"
#include "rxtx.h"
#include "rxtx/rtp_common.h"  // for rtp_common
#include "tfrc.h"
#include "transmit.h"
#include "tv.h"
#include "types.h"            // for video_frame (ptr only), video_mode
#include "utils/color_out.h"  // for TBOLD, color_printf
#include "utils/macros.h"     // for to_fourcc
#include "utils/misc.h"       // for format_in_si_units
#include "utils/pthread.h"    // for CHK_PTHR, ug_pthread_mutex_ini
#include "utils/text.h"       // for wrap_paragraph
#include "utils/thread.h"
#include "utils/worker.h"
#include "video_display.h"

struct audio_frame2;
struct display;

#define MAGIC    to_fourcc('R', 'T', 'u', 'r')
#define MOD_NAME "[rxtx/ultragrid_rtp] "

struct async_data {
        struct ultragrid_rtp_rxtx *s;
        struct video_frame *f;
};

struct ultragrid_rtp_rxtx {
        uint32_t magic;

        struct rtp_rxtx_common *rtp_common;

        enum video_mode  decoder_mode;
        struct display  *display_device;

        struct display  **display_copies; ///< some displays can be "forked"
                                         ///< and used simultaneously from
                                         ///< multiple decoders, here are
                                         ///< saved forked states
        unsigned display_copies_count;

        /**
         * This variables serve as a notification when asynchronous sending exits
         * @{ */
        struct async_data async_data;
        task_result_handle_t async_sending_task;
        /// @}

        long long int         send_bytes_total;
        struct module        *parent;

        time_ns_t start_time;

        struct module *receiver_mod;

        atomic_bool should_exit;
};

// protoypes
static struct vcodec_state *
new_video_decoder(struct ultragrid_rtp_rxtx *s, struct display *d);
static void destroy_video_decoder(void *state);

static void done(void *state)
{
        struct ultragrid_rtp_rxtx *s = state;
        for (unsigned i = 0; i < s->display_copies_count; ++i) {
                display_done(s->display_copies[i]);
        }
        rtp_rxtx_common_done(s->rtp_common);
        free(s);
}

static bool
parse_fmt(char *opts, rtp_common_params *params)
{
        char      *item     = nullptr;
        char      *save_ptr = nullptr;
        while ((item = strtok_r(opts, ":", &save_ptr))) {
                opts      = nullptr;
                char *val = strchr(item, '=');
                if (val) {
                        val += 1;
                }
                if (IS_PREFIX(item, "udp-gso")) {
                        if (!val || strcasecmp(val, "on") == 0) {
                                params->video_udp_gso = RTP_GSO_ON;
                        } else  if (strcasecmp(val, "force") == 0) {
                                params->video_udp_gso = RTP_GSO_ON;
                                extern int gso_force; // defined in transmit.c
                                gso_force = 1;
                        } else if (strcasecmp(val, "off") == 0) {
                                params->video_udp_gso = RTP_GSO_OFF;
                        } else {
                                char *endptr = nullptr;
                                long  count  = strtol(val, &endptr, 10);
                                if (count > 1 && count <= 64 && !*endptr) {
                                        params->video_udp_gso = (int) count;
                                        continue;
                                }
                                MSG(ERROR, "Wrong udp-gso argument: %s!\n",
                                    val);
                                return false;
                        }
                } else {
                        MSG(ERROR, "Wrong option: %s!\n", item);
                        return false;
                }
        }

        return true;
}

static void usage() {
        color_printf("Transport " TBOLD("ultragrid_rtp") " represents default UG TX.\n");
        color_printf("\nUsage:\n");
        color_printf("\t" TBOLD(TRED("-x ultragrid_rtp") "[:udp-gso[=<val>]]") "\n");
        color_printf_wrapped(
            "\n" TBOLD("udp-gso")
            " controls UDP Segmentation / Generic Segmentation Offload (Linux "
            "only) for video, affects TX only. Default is " TBOLD("off")
            " unless '" TBOLD("-l unlimited")
            "' is explicitly specified (in that case " TBOLD("on")
            "). Possible values:\n");
        color_printf("  - " TBOLD("off")
                     " - always disabled\n");
        color_printf(
            "  - " TBOLD("on")
            " - always enabled (same as the number 64 described below)\n");
        color_printf_wrapped(
            "  - " TBOLD("force")
            " - on (always) + enable UDP segments also where not "
            "efficient, notably when line-size is not divisible by 24 "
            "and exceeds packet size, eg. UYVY 8192 yields segment of just 2 "
            "9000 B packets (but 12 standard). Receiver must retain TX pixfmt "
            "otherwise the output may be broken!\n");
        color_printf_wrapped(
            "  - " TBOLD("[2-64]")
            " - same as \"on\" but limit maximal pkt count to "
            "specified value per offload (GSO fine-tuning)\n");
        color_printf("\n");
}

static void *
init(struct rxtx_params *params)
{
        rtp_common_params rtp_common_params = { .video_udp_gso = RTP_GSO_AUTOSELECT };
        if (strcmp(params->protocol_opts, "help") == 0) {
                usage();
                return INIT_NOERR;
        }
        char *fmt = strdup(params->protocol_opts);
        bool ret = parse_fmt(fmt, &rtp_common_params);
        free(fmt);
        if (!ret) {
                return nullptr;
        }

        struct ultragrid_rtp_rxtx *s = calloc(1, sizeof *s);

        s->magic          = MAGIC;
        s->decoder_mode   = params->decoder_mode;
        s->display_device = params->display_device;
        s->parent         = params->parent;
        s->start_time     = params->start_time;
        s->receiver_mod   = params->receiver_mod;
        s->async_sending_task = nullptr;
        int rc = rtp_rxtx_common_init(&s->rtp_common, params, &rtp_common_params);
        if (rc != 0) {
                done(s);
                return rc < 0 ? nullptr : INIT_NOERR;
        }

        const char *dec_use_codec = get_commandline_param("decoder-use-codec");
        if (dec_use_codec != nullptr && strcmp(dec_use_codec, "help") == 0) {
                destroy_video_decoder(new_video_decoder(s, params->display_device));
                done(s);
                return INIT_NOERR;
        }

        if (strlen(params->video_compression) == 0) {
                snprintf_ch(params->video_compression, "none");
        }
        return s;
}


static void join(void *state) {
        struct ultragrid_rtp_rxtx *s = state;
        if(s->async_sending_task){
                wait_task(s->async_sending_task);
                s->async_sending_task = nullptr;
        }
}

static void *send_video_frame_async_callback(void *arg);

static void
send_video_frame(void *state, struct video_frame *tx_frame)
{
        struct ultragrid_rtp_rxtx *s = state;
        struct rtp_rxtx_medium *video =
            &s->rtp_common->medium[TX_MEDIA_VIDEO];

        if (video->fec_state != nullptr) {
                struct video_frame *f = fec_encode_video_frame(
                    video->fec_state, tx_frame);
                tx_frame->callbacks.dispose(tx_frame);
                tx_frame = f;
        }

        if(s->async_sending_task){
                wait_task(s->async_sending_task);
                s->async_sending_task = nullptr;
        }
        rtp_rxtx_sender_do_housekeeping(s->rtp_common, TX_MEDIA_VIDEO);

        s->async_data.s = s;
        s->async_data.f = tx_frame;
        s->async_sending_task = task_run_async(send_video_frame_async_callback, &s->async_data);
}

static void *send_video_frame_async_callback(void *arg) {
        struct async_data *data = arg;
        struct ultragrid_rtp_rxtx *s    = data->s;
        struct rtp_rxtx_medium *video = &s->rtp_common->medium[TX_MEDIA_VIDEO];
        struct video_frame *tx_frame = data->f;

        CHK_PTHR(pthread_mutex_lock(&video->lock));
        tx_send(video->tx, tx_frame, video->network_device);
        CHK_PTHR(pthread_mutex_unlock(&video->lock));

        tx_frame->callbacks.dispose(tx_frame);

        return nullptr;
}

static void
receiver_process_messages(struct ultragrid_rtp_rxtx *s)
{
        struct msg_receiver *msg = nullptr;
        while ((msg = (struct msg_receiver *) check_message(s->receiver_mod))) {
                switch (msg->type) {
                case RECEIVER_MSG_VIDEO_PROP_CHANGED:
                        rtp_rxtx_set_pbuf_delay(
                            &s->rtp_common->medium[TX_MEDIA_VIDEO],
                            1.0 / msg->new_desc.fps);
                        free_message((struct message *) msg,
                                     new_response(RESPONSE_OK, nullptr));
                        break;
                default:
                        assert(0 && "Wrong message passed to "
                                    "ultragrid_rtp_rxtx::receiver_"
                                    "process_messages()");
                }
        }
}

/**
 * Removes display from decoders and effectively kills them. They cannot be used
 * until new display assigned.
 */
static void
remove_display_from_decoders(struct ultragrid_rtp_rxtx *s)
{
        struct rtp_rxtx_medium *video = &s->rtp_common->medium[TX_MEDIA_VIDEO];
        if (video->participants != nullptr) {
                pdb_iter_t it;
                struct pdb_e *cp = pdb_iter_init(video->participants, &it);
                while (cp != NULL) {
                        if (cp->decoder_state) {
                                video_decoder_deactivate(
                                    ((struct vcodec_state *) cp->decoder_state)
                                        ->decoder);
                        }
                        cp = pdb_iter_next(&it);
                }
                pdb_iter_done(&it);
        }
}

static void
destroy_video_decoder(void *state)
{
        struct vcodec_state *video_decoder_state =
            (struct vcodec_state *) state;

        if(!video_decoder_state) {
                return;
        }

        video_decoder_destroy(video_decoder_state->decoder);

        free(video_decoder_state);
}

static struct vcodec_state *
new_video_decoder(struct ultragrid_rtp_rxtx *s, struct display *d)
{
        struct vcodec_state *state = (struct vcodec_state *) calloc(1, sizeof(struct vcodec_state));

        if(state) {
                state->decoder = video_decoder_init(s->receiver_mod, s->decoder_mode,
                                d, s->rtp_common->encryption);

                if(!state->decoder) {
                        fprintf(stderr, "Error initializing decoder (incorrect '-M' or '-p' option?).\n");
                        free(state);
                        exit_uv(1);
                        return NULL;
                } else {
                        //decoder_register_display(state->decoder, uv->display_device);
                }
        }

        return state;
}

static void
should_exit(void *state) {
        struct ultragrid_rtp_rxtx *s = state;
        s->should_exit = true;
}

static void
display_buf_increase_warning(int size)
{
        log_msg(LOG_LEVEL_INFO, "\n***\nUnable to set buffer size to %sB.\n",
                format_in_si_units(size));

#if defined _WIN32
        log_msg(LOG_LEVEL_INFO, "See "
                                "https://github.com/CESNET/UltraGrid/wiki/"
                                "Extending-Network-Buffers-%%28Windows%%29 "
                                "for details.\n");
        return;
#endif /* defined _WIN32 */

#ifdef __APPLE__
#define SYSCTL_ENTRY "net.inet.udp.recvspace"
#else
#define SYSCTL_ENTRY "net.core.rmem_max"
#endif
        log_msg(
            LOG_LEVEL_INFO,
            "Please set " SYSCTL_ENTRY " value to %d or greater (see also\n"
            "https://github.com/CESNET/UltraGrid/wiki/OS-Setup-UltraGrid):\n"
#ifdef __APPLE__
            "\tsysctl -w kern.ipc.maxsockbuf=%d\n"
#endif
            "\tsysctl -w " SYSCTL_ENTRY "=%d\n"
            "To make this persistent, add these options (key=value) to "
            "/etc/sysctl.d/60-ultragrid.conf\n"
            "\n***\n\n",
            size,
#ifdef __APPLE__
            size * 4,
#endif /* __APPLE__ */
            size
        );
#undef SYSCTL_ENTRY
}

static void *
receiver_thread(void *arg)
{
        struct ultragrid_rtp_rxtx *s = arg;
        set_thread_name(__func__);
        struct rtp_rxtx_medium *video = &s->rtp_common->medium[TX_MEDIA_VIDEO];
        struct pdb_e *cp;
        int fr;
        int last_buf_size = rtp_get_recv_buf(video->network_device);

        fr = 1;

        time_ns_t last_not_timeout = 0;

        register_should_exit_callback(s->parent, should_exit, s);

        while (!s->should_exit) {
                struct timeval timeout;
                /* Housekeeping and RTCP... */
                time_ns_t curr_time = get_time_in_ns();
                uint32_t ts = (s->start_time - curr_time) / (100 * 1000 * 9); // at 90000 Hz

                rtp_update(video->network_device, curr_time);
                rtp_send_ctrl(video->network_device, ts, nullptr, curr_time);

                /* Receive packets from the network... The timeout is adjusted */
                /* to match the video capture rate, so the transmitter works.  */
                if (fr) {
                        curr_time = get_time_in_ns();
                        receiver_process_messages(s);
                        fr = 0;
                }

                timeout.tv_sec = 0;
                //timeout.tv_usec = 999999 / 59.94;
                // use longer timeout when we are not receivng any data
                if ((curr_time - last_not_timeout) > NS_IN_SEC) {
                        timeout.tv_usec = 100000;
                } else {
                        timeout.tv_usec = 1000;
                }
                const bool ret = rtp_recv_r(video->network_device, &timeout, ts);

                // timeout
                if (!ret) {
                        // processing is needed here in case we are not receiving any data
                        receiver_process_messages(s);
                        //printf("Failed to receive data\n");
                } else {
                        last_not_timeout = curr_time;
                }

                /* Decode and render for each participant in the conference... */
                pdb_iter_t it;
                cp = pdb_iter_init(video->participants, &it);
                while (cp != NULL) {
                        if (tfrc_feedback_is_due(cp->tfrc_state, curr_time)) {
                                debug_msg("tfrc rate %f\n",
                                          tfrc_feedback_txrate(cp->tfrc_state,
                                                               curr_time));
                        }

                        if(cp->decoder_state == NULL &&
                                        !pbuf_is_empty(cp->playout_buffer)) { // the second check is needed because we want to assign display to participant that really sends data
                                // we are assigning our display so we make sure it is removed from other display

                                struct multi_sources_supp_info supp_for_mult_sources;
                                size_t len = sizeof(struct multi_sources_supp_info);
                                int ret = display_ctl_property(s->display_device,
                                                DISPLAY_PROPERTY_SUPPORTS_MULTI_SOURCES, &supp_for_mult_sources, &len);
                                if (!ret) {
                                        supp_for_mult_sources.val = false;
                                }

                                struct display *d;
                                if (supp_for_mult_sources.val == false) {
                                        remove_display_from_decoders(s); // must be called before creating new decoder state
                                        d = s->display_device;
                                } else {
                                        d = supp_for_mult_sources.fork_display(supp_for_mult_sources.state);
                                        assert(d != NULL);
                                        s->display_copies = realloc(
                                            s->display_copies,
                                            (s->display_copies_count + 1) *
                                                sizeof *s->display_copies);
                                        s->display_copies[s->display_copies_count++] = d;
                                }

                                cp->decoder_state = new_video_decoder(s, d);
                                cp->decoder_state_deleter = destroy_video_decoder;

                                if (cp->decoder_state == NULL) {
                                        log_msg(LOG_LEVEL_FATAL, "Fatal: unable to create decoder state for "
                                                        "participant %u.\n", cp->ssrc);
                                        exit_uv(1);
                                        break;
                                }
                        }

                        struct vcodec_state *vdecoder_state = (struct vcodec_state *) cp->decoder_state;

                        /* Decode and render video... */
                        if (pbuf_decode
                            (cp->playout_buffer, curr_time, decode_video_frame, vdecoder_state)) {
                                fr = 1;
                        }

                        if(vdecoder_state && vdecoder_state->decoded % 100 == 99) {
                                int new_size = vdecoder_state->max_frame_size * 110ull / 100;
                                if(new_size > last_buf_size) {
                                        if (rtp_set_recv_buf(video->network_device, new_size)) {
                                                debug_msg("Recv buffer adjusted to %d\n", new_size);
                                        } else {
                                                display_buf_increase_warning(new_size);
                                        }
                                        last_buf_size = new_size;
                                }
                        }

                        pbuf_remove(cp->playout_buffer, curr_time);
                        cp = pdb_iter_next(&it);
                }
                pdb_iter_done(&it);
        }

        unregister_should_exit_callback(s->parent, should_exit, s);

        /* Because decoders work asynchronously we need to make sure
         * that display won't be called */
        remove_display_from_decoders(s);

        // pass poisoned pill to display
        display_put_frame(s->display_device, nullptr, PUTF_BLOCKING);

        return nullptr;
}

void
ultragrid_rtp_server_mode_help()
{
        color_printf(TBOLD("server mode")
                     " is one of " TBOLD("NAT traversal")
                     " techniques in UG.\n\n");
        char desc[] =
            "It is useful in cases when at least one end is " TBOLD("outside")
            " NAT. "
            "This end will become the \"server\" while the one behind "
            "NAT the client.\n\n";
        color_printf("%s", wrap_paragraph(desc));
        color_printf("Usage:\n");
        color_printf("\t" TBOLD("uv [uv_args] -S")
                     "\n\t\t the server\n");
        color_printf("\t" TBOLD("uv [uv_args] -C <server_address>")
                     "\n\t\t the client\n");
        color_printf("\nSee "
                     "also: <https://github.com/CESNET/UltraGrid/wiki/"
                     "NAT-traversal#server-mode>\nfor more details.\n");
}

static void
send_audio_frame(void *state, const struct audio_frame2 *frame)
{
        struct ultragrid_rtp_rxtx *s = state;
        struct rtp_rxtx_medium *audio = &s->rtp_common->medium[TX_MEDIA_AUDIO];

        rtp_rxtx_sender_do_housekeeping(s->rtp_common, TX_MEDIA_AUDIO);

        struct audio_frame2 *fec_frame = nullptr;
        if (audio->fec_state != nullptr) {
                frame = fec_frame =
                    fec_encode_audio_frame(audio->fec_state, frame);
        }

        audio_tx_send(
            s->rtp_common->medium[TX_MEDIA_AUDIO].tx,
            s->rtp_common->medium[TX_MEDIA_AUDIO].network_device, frame);
        audio_frame2_delete(fec_frame);
}

static bool
ctl_property(void *state, enum rxtx_property p,
                           void *val, size_t *len)
{
        struct ultragrid_rtp_rxtx *s = state;
        assert(s->magic == MAGIC);
        switch (p) {
        case GET_RTP_COMMON_STATE: {
                // NOLINTBEGIN(bugprone-sizeof-expression)
                assert(*len >= sizeof s->rtp_common);
                *len = sizeof s->rtp_common;
                // NOLINTEND(bugprone-sizeof-expression)
                memcpy(val, (void *) &s->rtp_common, *len);
                return true;
        }
        case RXTX_PROP_AUDIO_INTERLEAVED:
                return false; // *val=false implicitly (if false returned)
        case SET_ULTRAGRID_RTP_MUTLI_OUT: {
                assert(*len >= sizeof(bool));
                memcpy(&s->rtp_common->aplayback_supports_multiple_streams, val,
                       sizeof(bool));
                return true;
        }
        case SET_RTP_AUD_FRM_SZ: {
                int sz = 0;
                assert(*len >= sizeof sz);
                memcpy(&sz, val, sizeof sz);
                rtp_set_recv_buf(
                    s->rtp_common->medium[TX_MEDIA_AUDIO].network_device, sz);
                return true;
        }
        }
        MSG(WARNING, "Unexpected property %d queried!\n", (int) p);
        return false;
}

static struct rx_audio_frames *
recv_audio_frame(void *state)
{
        struct ultragrid_rtp_rxtx *s = state;
        return rtp_recv_audio_frame(s->rtp_common, decode_audio_frame);
}

static const struct rxtx_info ultragrid_rtp_rxtx_info = {
        .long_name    = "UltraGrid RTP",
        .create       = init,
        .done         = done,
        .ctl_property = ctl_property,

        .send_audio_frame = send_audio_frame,
        .recv_audio_frame = recv_audio_frame,

        .send_video_frame   = nullptr,
        .send_video_frame_c = send_video_frame,
        .video_recv_routine = receiver_thread,
        .join_video_sender  = join,
};

REGISTER_MODULE(ultragrid_rtp, &ultragrid_rtp_rxtx_info, LIBRARY_CLASS_RXTX,
                RXTX_ABI_VERSION);
