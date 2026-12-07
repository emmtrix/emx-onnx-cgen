/* Console chat bot for an LLM of the model zoo: the model compiled to C by
 * emx-onnx-cgen (model.c + model.bin), tokenizer and chat template compiled
 * to C by emx-tokenizer-cgen (tokenizer.c), the model's settings and the call
 * of its decode step in model_api.h (both written by llms.py chat), terminal
 * front end in console.c.
 *
 * The KV cache lives in the model's persistent state buffers.  Every turn
 * renders the whole conversation with the chat template, encodes it and
 * feeds only the tokens after the longest prefix already in the cache. */

#define _GNU_SOURCE
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#include "console.h"
#include "model_api.h"
#include "tokenizer.c"

#define VOCAB MODEL_VOCAB
#define MAX_MSGS 256
#define CHAT_TEXT_CAP (256 * 1024)
#define PROMPT_CAP (512 * 1024)
#define LINE_CAP 16384
/* Context kept free for an answer when old turns have to go. */
#define ANSWER_RESERVE (MODEL_CONTEXT / 4 < 64 ? MODEL_CONTEXT / 4 : 64)

struct options {
    const char *weights, *system, *prompt;
    float temperature, top_p, repetition_penalty;
    int top_k, max_new_tokens;
    uint64_t seed;
    bool stats, no_color;
};

struct sampler {
    uint64_t rng;
    unsigned char *in_context; /* VOCAB flags: token seen (repetition penalty) */
    int *candidates;
    float *probs;
};

/* ---- model step and KV cache bookkeeping ---- */

static uint32_t cache_ids[MODEL_CONTEXT]; /* tokens whose K/V are in the cache */
static size_t cache_len;
static float logits[VOCAB];

static void feed(uint32_t token)
{
    model_step(cache_len, token, logits);
    cache_ids[cache_len++] = token;
}

static bool is_stop_token(uint32_t token)
{
    if (token == TOK_EOS_ID)
        return true;
    for (size_t i = 0; i < sizeof model_stop_ids / sizeof model_stop_ids[0]; i++)
        if (token == model_stop_ids[i])
            return true;
    return false;
}

/* ---- sampling (defaults from the model's generation_config.json) ---- */

static uint64_t next_random(struct sampler *s)
{
    /* xorshift64* */
    s->rng ^= s->rng >> 12;
    s->rng ^= s->rng << 25;
    s->rng ^= s->rng >> 27;
    return s->rng * 0x2545F4914F6CDD1DULL;
}

static float uniform01(struct sampler *s)
{
    return (float)(next_random(s) >> 40) / (float)(1ULL << 24);
}

static void apply_repetition_penalty(struct sampler *s, float penalty)
{
    size_t i;
    if (penalty == 1.0f)
        return;
    memset(s->in_context, 0, VOCAB);
    for (i = 0; i < cache_len; i++)
        s->in_context[cache_ids[i]] = 1;
    for (i = 0; i < VOCAB; i++) {
        if (!s->in_context[i])
            continue;
        logits[i] = logits[i] > 0.0f ? logits[i] / penalty : logits[i] * penalty;
    }
}

static int argmax(void)
{
    int best = 0;
    for (int i = 1; i < VOCAB; i++)
        if (logits[i] > logits[best])
            best = i;
    return best;
}

/* The k largest logits, best first (k small: insertion into a sorted list). */
static int top_k_candidates(struct sampler *s, int k)
{
    int n = 0;
    for (int i = 0; i < VOCAB; i++) {
        float v = logits[i];
        if (n == k && v <= logits[s->candidates[n - 1]])
            continue;
        int j = n < k ? n++ : n - 1;
        while (j > 0 && logits[s->candidates[j - 1]] < v) {
            s->candidates[j] = s->candidates[j - 1];
            j--;
        }
        s->candidates[j] = i;
    }
    return n;
}

static uint32_t sample(struct sampler *s, const struct options *o)
{
    apply_repetition_penalty(s, o->repetition_penalty);
    if (o->temperature <= 0.0f)
        return (uint32_t)argmax();

    int n = top_k_candidates(s, o->top_k > 0 ? o->top_k : VOCAB);
    float max_logit = logits[s->candidates[0]];
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        s->probs[i] = expf((logits[s->candidates[i]] - max_logit) / o->temperature);
        sum += s->probs[i];
    }
    /* top-p: the smallest prefix of the sorted candidates reaching p */
    float cumulative = 0.0f;
    int keep = n;
    for (int i = 0; i < n; i++) {
        cumulative += s->probs[i] / sum;
        if (cumulative >= o->top_p) {
            keep = i + 1;
            break;
        }
    }
    float kept_sum = 0.0f;
    for (int i = 0; i < keep; i++)
        kept_sum += s->probs[i];
    float r = uniform01(s) * kept_sum;
    for (int i = 0; i < keep; i++) {
        r -= s->probs[i];
        if (r <= 0.0f)
            return (uint32_t)s->candidates[i];
    }
    return (uint32_t)s->candidates[keep - 1];
}

/* ---- conversation ---- */

struct conversation {
    struct tok_chat chat;
    struct tok_chat_msg msgs[MAX_MSGS];
    char text[CHAT_TEXT_CAP];
};

static void conversation_reset(struct conversation *c, const char *system)
{
    tok_chat_init(&c->chat, c->msgs, MAX_MSGS, c->text, CHAT_TEXT_CAP);
    if (*system) /* "" leaves the system prompt to the chat template */
        tok_chat_add(&c->chat, "system", 6, system, strlen(system), NULL, 0);
}

static bool msg_is(const struct conversation *c, size_t i, const char *role)
{
    if (i >= c->chat.n)
        return false;
    const struct tok_chat_msg *m = &c->msgs[i];
    return m->len[0] == strlen(role) && !memcmp(c->text + m->off[0], role, m->len[0]);
}

static const char *msg_text(const struct conversation *c, size_t i, int *len)
{
    *len = (int)c->msgs[i].len[1];
    return c->text + c->msgs[i].off[1];
}

/* Removes messages [first, first + count) by rebuilding the conversation
 * (which also compacts its text buffer). */
static void conversation_erase(struct conversation *c, size_t first, size_t count)
{
    static struct conversation tmp;
    tok_chat_init(&tmp.chat, tmp.msgs, MAX_MSGS, tmp.text, CHAT_TEXT_CAP);
    for (size_t i = 0; i < c->chat.n; i++) {
        const struct tok_chat_msg *m = &c->msgs[i];
        if (i < first || i >= first + count)
            tok_chat_add(&tmp.chat, c->text + m->off[0], m->len[0], c->text + m->off[1],
                         m->len[1], NULL, 0);
    }
    c->chat.n = 0;
    c->chat.used = 0;
    for (size_t i = 0; i < tmp.chat.n; i++) {
        const struct tok_chat_msg *m = &tmp.msgs[i];
        tok_chat_add(&c->chat, tmp.text + m->off[0], m->len[0], tmp.text + m->off[1],
                     m->len[1], NULL, 0);
    }
}

/* Renders and encodes the conversation with the generation prompt.
 * Returns the number of tokens, or 0 on error. */
static size_t encode_conversation(struct conversation *c, char *prompt, uint32_t *ids,
                                  size_t ids_cap)
{
    size_t len = tok_chat_render(&c->chat, true, NULL, NULL, 0, prompt, PROMPT_CAP);
    if (len == TOK_NONE || len == TOK_CHAT_ERROR)
        return 0;
    size_t n = tok_encode(prompt, len, ids, ids_cap);
    return n == TOK_NONE ? 0 : n;
}

/* ---- the chat session ---- */

struct chat {
    struct options o;
    struct sampler s;
    struct conversation conv;
    double weights_mib;
};

static double now_seconds(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* Generates the answer to the conversation, which ends with a user message.
 * Returns false if there is none (error or cancelled). */
static bool answer(struct chat *ch)
{
    static char prompt[PROMPT_CAP];
    static uint32_t ids[MODEL_CONTEXT * 4];
    static uint32_t stream_buf[256];
    static char piece[768 * 257];
    static char reply[CHAT_TEXT_CAP];
    struct conversation *c = &ch->conv;
    const struct options *o = &ch->o;
    size_t first = msg_is(c, 0, "system") ? 1 : 0, n;

    for (;;) {
        n = encode_conversation(c, prompt, ids, sizeof ids / sizeof ids[0]);
        if (n == 0) {
            con_note(ST_ERROR, "The chat template or the tokenizer failed.");
            c->chat.n--;
            return false;
        }
        if (n + (size_t)o->max_new_tokens <= MODEL_CONTEXT || n + ANSWER_RESERVE <= MODEL_CONTEXT)
            break;
        if (c->chat.n < first + 3) {
            con_note(ST_ERROR, "The message is too long for the %d-token context.",
                     MODEL_CONTEXT);
            c->chat.n--;
            return false;
        }
        conversation_erase(c, first, 2);
        con_note(ST_DIM, "Context full: the oldest exchange was dropped.");
    }

    /* Reuse the longest cached prefix; at least the last token is fed. */
    size_t keep = 0;
    while (keep < cache_len && keep + 1 < n && cache_ids[keep] == ids[keep])
        keep++;
    if (keep < cache_len && !MODEL_STATE_TRUNCATES) {
        /* A recurrent state (conv, SSM) holds all tokens fed: start over. */
        model_state_reset();
        keep = 0;
    }
    cache_len = keep;

    con_busy_begin();
    double t0 = now_seconds();
    size_t prompt_tokens = n - keep;
    for (size_t i = keep; i < n && !con_interrupted; i++) {
        con_status("Reading %zu/%zu tokens", i - keep + 1, prompt_tokens);
        feed(ids[i]);
    }
    if (con_interrupted) {
        con_status_clear();
        con_busy_end();
        con_note(ST_DIM, "Cancelled.");
        c->chat.n--;
        return false;
    }
    double t1 = now_seconds();

    struct tok_stream stream = {stream_buf, 256, 0, 0, true};
    size_t reply_len = 0;
    int generated = 0;
    bool started = false, finished = false;
    con_status("Thinking");
    while (generated < o->max_new_tokens && cache_len < MODEL_CONTEXT && !con_interrupted) {
        uint32_t token = sample(&ch->s, o);
        if (is_stop_token(token)) {
            finished = true;
            break;
        }
        size_t w = tok_decode_step(&stream, token, piece, sizeof piece);
        if (w != TOK_NONE && w != TOK_NONE - 1 && w > 0) {
            if (!started) {
                con_status_clear();
                md_begin();
                started = true;
            }
            md_write(piece, w);
            if (reply_len + w <= sizeof reply) {
                memcpy(reply + reply_len, piece, w);
                reply_len += w;
            }
        }
        if (stream.n == stream.cap) /* keep the window bounded */
            stream = (struct tok_stream){stream_buf, 256, 0, 0, true};
        feed(token);
        generated++;
    }
    double t2 = now_seconds();
    if (!started) {
        con_status_clear();
        md_begin();
    }
    md_end();
    con_busy_end();

    if (con_interrupted)
        con_note(ST_DIM, "Stopped.");
    else if (!finished)
        con_note(ST_DIM, "Cut off after %d tokens (/max raises the limit).", generated);
    if (!tok_chat_add(&c->chat, "assistant", 9, reply, reply_len, NULL, 0)) {
        con_note(ST_ERROR, "The conversation buffer is full: starting over.");
        conversation_reset(c, o->system);
    }
    if (o->stats)
        con_note(ST_DIM, "%zu prompt tokens at %.1f tok/s · %d answer tokens at %.1f tok/s · "
                 "context %zu/%d",
                 prompt_tokens, prompt_tokens / (t1 - t0 + 1e-9), generated,
                 generated / (t2 - t1 + 1e-9), cache_len, MODEL_CONTEXT);
    return true;
}

/* ---- commands ---- */

typedef void command_fn(struct chat *ch, const char *arg);

struct command {
    const char *name, *args, *help;
    command_fn *fn;
};

static const struct command commands[];

static void cmd_help(struct chat *ch, const char *arg)
{
    (void)ch, (void)arg;
    printf("\n  %sCommands%s %s(unique prefixes work: /r, /sy)%s\n", sty(ST_BOLD), sty(ST_RESET),
           sty(ST_DIM), sty(ST_RESET));
    for (const struct command *c = commands; c->name; c++) {
        char head[32];
        snprintf(head, sizeof head, "/%s %s", c->name, c->args);
        printf("    %s%-16s%s %s\n", sty(ST_ACCENT), head, sty(ST_RESET), c->help);
    }
    printf("\n  %sKeys%s\n", sty(ST_BOLD), sty(ST_RESET));
    static const char *keys[][2] = {
        {"Enter", "send"},
        {"Alt+Enter, \\ Enter", "new line (pasted text keeps its lines)"},
        {"Up, Down", "previous inputs (kept across sessions)"},
        {"Ctrl+Left/Right", "move by word; Home/End, Ctrl+A/E line start/end"},
        {"Ctrl+U/K/W", "delete to line start / to line end / the word before"},
        {"Ctrl+C", "stop the answer, or clear the input"},
        {"Ctrl+L, Ctrl+D", "clear the screen, quit"},
    };
    for (size_t i = 0; i < sizeof keys / sizeof keys[0]; i++)
        printf("    %s%-19s%s %s\n", sty(ST_ACCENT), keys[i][0], sty(ST_RESET), keys[i][1]);
}

static void cmd_new(struct chat *ch, const char *arg)
{
    (void)arg;
    conversation_reset(&ch->conv, ch->o.system);
    con_note(ST_DIM, "New conversation.");
}

static void cmd_retry(struct chat *ch, const char *arg)
{
    (void)arg;
    struct conversation *c = &ch->conv;
    if (msg_is(c, c->chat.n - 1, "assistant"))
        c->chat.n--;
    if (!c->chat.n || !msg_is(c, c->chat.n - 1, "user")) {
        con_note(ST_DIM, "Nothing to answer again.");
        return;
    }
    answer(ch);
}

static void cmd_undo(struct chat *ch, const char *arg)
{
    (void)arg;
    struct conversation *c = &ch->conv;
    size_t n = c->chat.n;
    if (n && msg_is(c, n - 1, "assistant"))
        n--;
    if (!n || !msg_is(c, n - 1, "user")) {
        con_note(ST_DIM, "Nothing to undo.");
        return;
    }
    int len;
    const char *text = msg_text(c, n - 1, &len);
    con_note(ST_DIM, "Removed: \"%.*s%s\"", len > 60 ? 60 : len, text, len > 60 ? "…" : "");
    c->chat.n = n - 1;
}

static void cmd_system(struct chat *ch, const char *arg)
{
    if (!*arg) {
        con_note(ST_DIM, "System prompt: %s",
                 *ch->o.system ? ch->o.system : "(the chat template's default)");
        return;
    }
    ch->o.system = strdup(arg);
    conversation_reset(&ch->conv, ch->o.system);
    con_note(ST_DIM, "System prompt set; new conversation.");
}

static void cmd_temp(struct chat *ch, const char *arg)
{
    if (*arg) {
        float t = strtof(arg, NULL);
        if (t < 0.0f || t > 5.0f) {
            con_note(ST_ERROR, "The temperature must be in [0, 5].");
            return;
        }
        ch->o.temperature = t;
    }
    con_note(ST_DIM, "Temperature %.2f%s", ch->o.temperature,
             ch->o.temperature <= 0.0f ? " (greedy)" : "");
}

static void cmd_max(struct chat *ch, const char *arg)
{
    if (*arg) {
        int n = atoi(arg);
        if (n < 1 || n > MODEL_CONTEXT - ANSWER_RESERVE) {
            con_note(ST_ERROR, "The limit must be in [1, %d].", MODEL_CONTEXT - ANSWER_RESERVE);
            return;
        }
        ch->o.max_new_tokens = n;
    }
    con_note(ST_DIM, "At most %d tokens per answer.", ch->o.max_new_tokens);
}

static void cmd_stats(struct chat *ch, const char *arg)
{
    (void)arg;
    ch->o.stats = !ch->o.stats;
    con_note(ST_DIM, "Speed line %s.", ch->o.stats ? "on" : "off");
}

static void cmd_info(struct chat *ch, const char *arg)
{
    (void)arg;
    const struct options *o = &ch->o;
    con_note(ST_BOLD, "%s", MODEL_NAME);
    con_note(ST_DIM, "weights %s (%.0f MiB) · context %zu/%d tokens · %zu messages",
             o->weights, ch->weights_mib, cache_len, MODEL_CONTEXT, ch->conv.chat.n);
    con_note(ST_DIM, "temperature %.2f · top-k %d · top-p %.2f · repetition penalty %.2f · "
             "max %d tokens",
             o->temperature, o->top_k, o->top_p, o->repetition_penalty, o->max_new_tokens);
}

static bool write_conversation(const struct conversation *c, FILE *f, size_t from)
{
    for (size_t i = from; i < c->chat.n; i++) {
        int len;
        const char *text = msg_text(c, i, &len);
        const char *role = msg_is(c, i, "user")        ? "You"
                           : msg_is(c, i, "assistant") ? "Assistant"
                                                       : "System";
        fprintf(f, "%s### %s\n\n%.*s\n", i > from ? "\n" : "", role, len, text);
    }
    return !ferror(f);
}

static void cmd_save(struct chat *ch, const char *arg)
{
    if (!*arg) {
        con_note(ST_ERROR, "Usage: /save FILE");
        return;
    }
    FILE *f = fopen(arg, "w");
    bool ok = f && write_conversation(&ch->conv, f, 0);
    if (f)
        ok = !fclose(f) && ok;
    if (ok)
        con_note(ST_DIM, "Saved %zu messages to %s.", ch->conv.chat.n, arg);
    else
        con_note(ST_ERROR, "Cannot write %s.", arg);
}

static void cmd_copy(struct chat *ch, const char *arg)
{
    (void)arg;
    struct conversation *c = &ch->conv;
    if (!c->chat.n || !msg_is(c, c->chat.n - 1, "assistant")) {
        con_note(ST_DIM, "No answer to copy.");
        return;
    }
    FILE *f = fopen("/dev/clipboard", "w"); /* Cygwin's clipboard device */
    int len;
    const char *text = msg_text(c, c->chat.n - 1, &len);
    if (f && fwrite(text, 1, (size_t)len, f) == (size_t)len && !fclose(f))
        con_note(ST_DIM, "Copied the last answer to the clipboard.");
    else
        con_note(ST_ERROR, "No clipboard (/dev/clipboard needs Cygwin).");
}

static void cmd_clear(struct chat *ch, const char *arg)
{
    (void)ch, (void)arg;
    con_clear_screen();
}

static const struct command commands[] = {
    {"help", "", "commands and keys", cmd_help},
    {"new", "", "start a new conversation (also /reset)", cmd_new},
    {"retry", "", "answer the last message again", cmd_retry},
    {"undo", "", "remove the last exchange", cmd_undo},
    {"system", "[TEXT]", "show or set the system prompt (starts over)", cmd_system},
    {"temp", "[T]", "show or set the temperature, 0 = greedy", cmd_temp},
    {"max", "[N]", "show or set the tokens per answer", cmd_max},
    {"stats", "", "speed line after each answer on/off", cmd_stats},
    {"info", "", "model, settings, context usage", cmd_info},
    {"save", "FILE", "save the conversation as Markdown", cmd_save},
    {"copy", "", "copy the last answer to the clipboard", cmd_copy},
    {"clear", "", "clear the screen", cmd_clear},
    {"quit", "", "leave (also /exit, Ctrl+D)", NULL},
    {NULL, NULL, NULL, NULL},
};

/* Runs a "/command arg" line.  Returns false for /quit. */
static bool run_command(struct chat *ch, char *line)
{
    char *name = line + 1, *arg = name + strcspn(name, " \t");
    size_t len = (size_t)(arg - name);
    arg += strspn(arg, " \t");
    if ((len == 5 && !strncmp(name, "reset", 5)) || (len == 4 && !strncmp(name, "exit", 4)))
        name = len == 5 ? "new" : "quit", len = strlen(name);
    const struct command *match = NULL;
    int matches = 0;
    for (const struct command *c = commands; c->name; c++) {
        if (strlen(c->name) == len && !strncmp(c->name, name, len)) {
            match = c, matches = 1;
            break;
        }
        if (len && !strncmp(c->name, name, len))
            match = c, matches++;
    }
    if (matches != 1) {
        con_note(ST_ERROR, "%s command /%.*s. /help lists the commands.",
                 matches ? "Ambiguous" : "Unknown", (int)len, name);
        return true;
    }
    if (!match->fn)
        return false;
    match->fn(ch, arg);
    return true;
}

/* ---- start-up ---- */

static void usage(const char *argv0)
{
    fprintf(stderr,
            "usage: %s [options]\n"
            "  -w, --weights FILE      weight file (default: model.bin)\n"
            "  -s, --system TEXT       system prompt (\"\": the chat template's)\n"
            "  -p, --prompt TEXT       answer TEXT and exit\n"
            "  -t, --temperature T     0 = greedy (default %g)\n"
            "  --top-k K               (default %d)\n"
            "  --top-p P               (default %g)\n"
            "  --repetition-penalty R  (default %g)\n"
            "  -n, --max-new N         tokens per answer (default 512)\n"
            "  --seed N                random seed (default: time)\n"
            "  --no-stats              no speed line after the answers\n"
            "  --no-color              no colors (also NO_COLOR=1)\n"
            "Sampling defaults come from the model's generation_config.json.\n"
            "The input history is kept in ./.emx_chat_history; EMX_CHAT_HISTORY=FILE\n"
            "moves it, EMX_CHAT_HISTORY= turns it off.\n",
            argv0, MODEL_TEMPERATURE, MODEL_TOP_K, MODEL_TOP_P, MODEL_REPETITION_PENALTY);
}

static bool parse_options(int argc, char **argv, struct options *o)
{
    *o = (struct options){.weights = "model.bin", .system = MODEL_SYSTEM_PROMPT,
                          .temperature = MODEL_TEMPERATURE,
                          .top_p = MODEL_TOP_P, .repetition_penalty = MODEL_REPETITION_PENALTY,
                          .top_k = MODEL_TOP_K, .max_new_tokens = 512,
                          .seed = (uint64_t)time(NULL), .stats = true};
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const char *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(a, "--stats") || !strcmp(a, "--no-stats")) {
            o->stats = a[2] == 's';
            continue;
        }
        if (!strcmp(a, "--no-color")) {
            o->no_color = true;
            continue;
        }
        if (!strcmp(a, "-h") || !strcmp(a, "--help") || !v)
            return false;
        if (!strcmp(a, "-w") || !strcmp(a, "--weights"))
            o->weights = v;
        else if (!strcmp(a, "-s") || !strcmp(a, "--system"))
            o->system = v;
        else if (!strcmp(a, "-p") || !strcmp(a, "--prompt"))
            o->prompt = v;
        else if (!strcmp(a, "-t") || !strcmp(a, "--temperature"))
            o->temperature = strtof(v, NULL);
        else if (!strcmp(a, "--top-k"))
            o->top_k = atoi(v);
        else if (!strcmp(a, "--top-p"))
            o->top_p = strtof(v, NULL);
        else if (!strcmp(a, "--repetition-penalty"))
            o->repetition_penalty = strtof(v, NULL);
        else if (!strcmp(a, "-n") || !strcmp(a, "--max-new"))
            o->max_new_tokens = atoi(v);
        else if (!strcmp(a, "--seed"))
            o->seed = strtoull(v, NULL, 10);
        else
            return false;
        i++;
    }
    if (o->seed == 0)
        o->seed = 1;
    if (o->max_new_tokens > MODEL_CONTEXT / 2)
        o->max_new_tokens = MODEL_CONTEXT / 2;
    return true;
}

static bool load_model(struct chat *ch)
{
    struct stat st;
    ch->weights_mib = stat(ch->o.weights, &st) == 0 ? st.st_size / 1048576.0 : 0.0;
    con_status("Loading %s", ch->o.weights);
    double t0 = now_seconds();
    bool ok = model_open(ch->o.weights);
    con_status_clear();
    if (!ok) {
        con_note(ST_ERROR, "Cannot load the weights from %s.", ch->o.weights);
        con_note(ST_DIM, "Run the chat next to model.bin, or pass the weight file with -w FILE.");
        return false;
    }
    if (con.tty_out) {
        printf("\n  %s◆ %s%s\n", sty(ST_ACCENT), MODEL_NAME, sty(ST_RESET));
        con_note(ST_DIM, "Plain C generated by emx-onnx-cgen and emx-tokenizer-cgen");
        con_note(ST_DIM, "%.0f MiB weights loaded in %.1f s · %d-token context",
                 ch->weights_mib, now_seconds() - t0, MODEL_CONTEXT);
        con_note(ST_DIM, "Type a message. /help lists commands and keys, Ctrl+D quits.");
    }
    return true;
}

int main(int argc, char **argv)
{
    static struct chat ch;
    static char line[LINE_CAP];

    if (!parse_options(argc, argv, &ch.o)) {
        usage(argv[0]);
        return 2;
    }
    con_init(ch.o.no_color);
    ch.s.rng = ch.o.seed;
    ch.s.in_context = malloc(VOCAB);
    ch.s.candidates = malloc(sizeof(int) * VOCAB);
    ch.s.probs = malloc(sizeof(float) * VOCAB);
    if (!ch.s.in_context || !ch.s.candidates || !ch.s.probs)
        return 1;
    if (!load_model(&ch))
        return 1;
    conversation_reset(&ch.conv, ch.o.system);

    if (ch.o.prompt) {
        tok_chat_add(&ch.conv.chat, "user", 4, ch.o.prompt, strlen(ch.o.prompt), NULL, 0);
        bool ok = answer(&ch);
        model_close();
        return ok ? 0 : 1;
    }

    /* The input history stays in the working directory unless
       EMX_CHAT_HISTORY names another file; an empty value turns it off. */
    const char *history_path = getenv("EMX_CHAT_HISTORY");
    if (!history_path)
        history_path = ".emx_chat_history";
    if (*history_path)
        con_history_load(history_path);
    con_title(MODEL_NAME " · chat");
    char prompt[64];
    snprintf(prompt, sizeof prompt, "%s›%s ", sty(ST_USER), sty(ST_RESET));
    for (;;) {
        putchar('\n');
        int len = con_readline(prompt, 2, line, sizeof line);
        if (len == -1)
            break;
        if (len == -2) {
            if (!line[0])
                con_note(ST_DIM, "Ctrl+D or /quit leaves.");
            continue;
        }
        char *text = line + strspn(line, " \t\n");
        if (!*text)
            continue;
        con_history_add(text);
        if (text[0] == '/' && text[1] != '/') {
            if (!run_command(&ch, text))
                break;
            continue;
        }
        if (text[0] == '/')
            text++; /* "//text" sends "/text" */
        if (!tok_chat_add(&ch.conv.chat, "user", 4, text, strlen(text), NULL, 0)) {
            con_note(ST_ERROR, "The conversation buffer is full: starting over.");
            conversation_reset(&ch.conv, ch.o.system);
            tok_chat_add(&ch.conv.chat, "user", 4, text, strlen(text), NULL, 0);
        }
        putchar('\n');
        answer(&ch);
    }
    if (*history_path)
        con_history_save(history_path);
    model_close();
    return 0;
}
