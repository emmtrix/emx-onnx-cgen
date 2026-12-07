#define _GNU_SOURCE
#include "console.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>

struct console con;
volatile sig_atomic_t con_interrupted;
static struct termios saved_termios;
static bool termios_changed;

static void restore_terminal(void)
{
    if (termios_changed)
        tcsetattr(0, TCSAFLUSH, &saved_termios);
    if (con.tty_out)
        fputs("\033[?25h\033[?2004l\033[0m", stdout);
}

void con_init(bool no_color)
{
    const char *term = getenv("TERM");
    con.tty_in = isatty(0);
    con.tty_out = isatty(1);
    con.color = con.tty_out && !no_color && !getenv("NO_COLOR")
                && !(term && !strcmp(term, "dumb"));
    if (con.tty_in)
        tcgetattr(0, &saved_termios);
    atexit(restore_terminal);
}

const char *sty(const char *sgr)
{
    static char ring[8][24];
    static unsigned next;
    char *s = ring[next++ % 8];
    if (!con.color)
        return "";
    snprintf(s, sizeof ring[0], "\033[%sm", sgr);
    return s;
}

int con_columns(void)
{
    struct winsize ws;
    return ioctl(1, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 10 ? ws.ws_col : 80;
}

void con_title(const char *title)
{
    if (con.tty_out)
        printf("\033]0;%s\007", title);
}

void con_clear_screen(void)
{
    if (con.tty_out)
        fputs("\033[H\033[2J\033[3J", stdout);
}

void con_note(const char *sgr, const char *fmt, ...)
{
    FILE *out = con.tty_out ? stdout : stderr; /* piped stdout: only the answers */
    va_list ap;
    va_start(ap, fmt);
    fprintf(out, "  %s", sty(sgr));
    vfprintf(out, fmt, ap);
    fprintf(out, "%s\n", sty(ST_RESET));
    va_end(ap);
    fflush(out);
}

/* ---- UTF-8 ---- */

static int utf8_len(unsigned char c)
{
    return c < 0xC0 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
}

/* Terminal columns of the character at s (n bytes): 2 for East Asian wide
 * characters and emoji, 0 for combining marks. */
static int char_width(const char *s, int n)
{
    const unsigned char *u = (const unsigned char *)s;
    unsigned cp = n == 1 ? u[0]
                  : n == 2 ? (u[0] & 0x1Fu) << 6 | (u[1] & 0x3Fu)
                  : n == 3 ? (u[0] & 0x0Fu) << 12 | (u[1] & 0x3Fu) << 6 | (u[2] & 0x3Fu)
                           : (u[0] & 0x07u) << 18 | (u[1] & 0x3Fu) << 12 | (u[2] & 0x3Fu) << 6
                                 | (u[3] & 0x3Fu);
    if (cp >= 0x300 && cp <= 0x36F)
        return 0;
    if ((cp >= 0x1100 && cp <= 0x115F) || (cp >= 0x2E80 && cp <= 0xA4CF)
        || (cp >= 0xAC00 && cp <= 0xD7A3) || (cp >= 0xF900 && cp <= 0xFAFF)
        || (cp >= 0xFE30 && cp <= 0xFE4F) || (cp >= 0xFF00 && cp <= 0xFF60)
        || (cp >= 0xFFE0 && cp <= 0xFFE6) || (cp >= 0x1F300 && cp <= 0x1FAFF)
        || (cp >= 0x20000 && cp <= 0x3FFFD))
        return 2;
    return 1;
}

static int char_len(const char *s, size_t avail)
{
    int n = utf8_len((unsigned char)s[0]);
    return (size_t)n <= avail ? n : 1;
}

/* ---- history ---- */

#define HISTORY_MAX 500
static char *history[HISTORY_MAX];
static int history_n;

void con_history_add(const char *line)
{
    if (!*line || (history_n && !strcmp(history[history_n - 1], line)))
        return;
    if (history_n == HISTORY_MAX) {
        free(history[0]);
        memmove(history, history + 1, sizeof history[0] * (HISTORY_MAX - 1));
        history_n--;
    }
    history[history_n++] = strdup(line);
}

/* One entry per line; '\\' and '\n' escaped as "\\\\" and "\\n". */
void con_history_load(const char *path)
{
    static char line[16384];
    FILE *f = fopen(path, "r");
    if (!f)
        return;
    while (fgets(line, sizeof line, f)) {
        char *r = line, *w = line;
        for (; *r && *r != '\n'; r++)
            *w++ = r[0] == '\\' && r[1] ? (++r, *r == 'n' ? '\n' : *r) : *r;
        *w = '\0';
        con_history_add(line);
    }
    fclose(f);
}

void con_history_save(const char *path)
{
    FILE *f = fopen(path, "w");
    if (!f)
        return;
    for (int i = 0; i < history_n; i++) {
        for (const char *p = history[i]; *p; p++)
            fputs(*p == '\n' ? "\\n" : *p == '\\' ? "\\\\" : (char[2]){*p, 0}, f);
        fputc('\n', f);
    }
    fclose(f);
}

/* ---- line editor ---- */

struct editor {
    char *buf;
    size_t cap, len, pos;
    const char *prompt;
    int prompt_width, cursor_row;
};

/* Redraws prompt and buffer (wrapped, '\n' continues under the prompt) and
 * places the cursor. */
static void ed_refresh(struct editor *e)
{
    int cols = con_columns(), row = 0, col = e->prompt_width, crow = 0, ccol = col;
    fputs("\r", stdout);
    if (e->cursor_row > 0)
        printf("\033[%dA", e->cursor_row);
    printf("\033[J%s", e->prompt);
    for (size_t i = 0;;) {
        if (i < e->len && e->buf[i] == '\n') {
            if (i == e->pos)
                crow = row, ccol = col;
            printf("\r\n%*s", e->prompt_width, "");
            row++, col = e->prompt_width, i++;
            continue;
        }
        int n = i < e->len ? char_len(e->buf + i, e->len - i) : 1;
        int w = i < e->len ? char_width(e->buf + i, n) : 1;
        if (col + w > cols) {
            fputs("\r\n", stdout);
            row++, col = 0;
        }
        if (i == e->pos)
            crow = row, ccol = col;
        if (i >= e->len)
            break;
        fwrite(e->buf + i, 1, (size_t)n, stdout);
        col += w, i += (size_t)n;
    }
    if (row > crow)
        printf("\033[%dA", row - crow);
    fputs("\r", stdout);
    if (ccol > 0)
        printf("\033[%dC", ccol);
    e->cursor_row = crow;
    fflush(stdout);
}

static size_t prev_char(const char *b, size_t pos)
{
    do
        pos--;
    while (pos > 0 && (b[pos] & 0xC0) == 0x80);
    return pos;
}

static size_t next_char(const char *b, size_t len, size_t pos)
{
    do
        pos++;
    while (pos < len && (b[pos] & 0xC0) == 0x80);
    return pos;
}

static size_t word_start(const char *b, size_t pos)
{
    while (pos > 0 && b[pos - 1] == ' ')
        pos--;
    while (pos > 0 && b[pos - 1] != ' ' && b[pos - 1] != '\n')
        pos--;
    return pos;
}

static size_t word_end(const char *b, size_t len, size_t pos)
{
    while (pos < len && b[pos] == ' ')
        pos++;
    while (pos < len && b[pos] != ' ' && b[pos] != '\n')
        pos++;
    return pos;
}

static void ed_insert(struct editor *e, const char *s, size_t n)
{
    if (e->len + n >= e->cap)
        return;
    memmove(e->buf + e->pos + n, e->buf + e->pos, e->len - e->pos);
    memcpy(e->buf + e->pos, s, n);
    e->len += n, e->pos += n;
}

static void ed_delete(struct editor *e, size_t from, size_t to)
{
    memmove(e->buf + from, e->buf + to, e->len - to);
    e->len -= to - from;
    e->pos = e->pos > to ? e->pos - (to - from) : e->pos > from ? from : e->pos;
}

static void ed_load(struct editor *e, const char *s)
{
    size_t n = strlen(s);
    if (n >= e->cap)
        n = e->cap - 1;
    memcpy(e->buf, s, n);
    e->len = e->pos = n;
}

enum {
    K_NONE = 256, K_UP, K_DOWN, K_LEFT, K_RIGHT, K_HOME, K_END, K_DEL, K_WORD_LEFT,
    K_WORD_RIGHT, K_NEWLINE, K_PASTE_BEGIN, K_PASTE_END
};

static int read_byte(void)
{
    unsigned char c;
    return read(0, &c, 1) == 1 ? c : -1;
}

/* The key of an escape sequence (ESC already read): xterm CSI/SS3 keys,
 * Alt+Enter, Alt+B/F and bracketed paste. */
static int read_escape(void)
{
    int c = read_byte(), first = 0, num = 0, params = 0;
    if (c == '\r' || c == '\n')
        return K_NEWLINE;
    if (c == 'b' || c == 'f')
        return c == 'b' ? K_WORD_LEFT : K_WORD_RIGHT;
    if (c != '[' && c != 'O')
        return K_NONE;
    while ((c = read_byte()) >= 0 && ((c >= '0' && c <= '9') || c == ';')) {
        if (c == ';')
            first = num, num = 0, params++;
        else
            num = num * 10 + c - '0';
    }
    bool ctrl = params > 0 && (num == 5 || num == 3); /* Ctrl or Alt */
    if (!params)
        first = num;
    switch (c) {
    case 'A': return K_UP;
    case 'B': return K_DOWN;
    case 'C': return ctrl ? K_WORD_RIGHT : K_RIGHT;
    case 'D': return ctrl ? K_WORD_LEFT : K_LEFT;
    case 'H': return K_HOME;
    case 'F': return K_END;
    case '~':
        switch (first) {
        case 1: case 7: return K_HOME;
        case 4: case 8: return K_END;
        case 3: return K_DEL;
        case 200: return K_PASTE_BEGIN;
        case 201: return K_PASTE_END;
        }
    }
    return K_NONE;
}

static int readline_piped(const char *prompt, char *buf, size_t cap)
{
    if (con.tty_out)
        fputs(prompt, stdout);
    if (!fgets(buf, (int)cap, stdin))
        return -1;
    size_t n = strcspn(buf, "\r\n");
    buf[n] = '\0';
    if (con.tty_out)
        printf("%s\n", buf);
    return (int)n;
}

int con_readline(const char *prompt, int prompt_width, char *buf, size_t cap)
{
    if (!con.tty_in)
        return readline_piped(prompt, buf, cap);
    struct termios raw = saved_termios;
    raw.c_iflag &= ~(tcflag_t)(BRKINT | ICRNL | INPCK | ISTRIP | IXON);
    raw.c_lflag &= ~(tcflag_t)(ECHO | ICANON | IEXTEN | ISIG);
    raw.c_cc[VMIN] = 1, raw.c_cc[VTIME] = 0;
    tcsetattr(0, TCSAFLUSH, &raw);
    termios_changed = true;
    fputs("\033[?2004h", stdout);

    struct editor e = {buf, cap, 0, 0, prompt, prompt_width, 0};
    int hist = history_n, result = -3;
    char *draft = NULL;
    bool paste = false;
    ed_refresh(&e);
    while (result == -3) {
        int c = read_byte();
        if (c == 27)
            c = read_escape();
        switch (c) {
        case -1: result = -1; break;
        case '\r': case '\n':
            if (paste)
                ed_insert(&e, "\n", 1);
            else if (e.pos == e.len && e.len && buf[e.len - 1] == '\\')
                buf[e.len - 1] = '\n'; /* "\" at the end continues the input */
            else
                result = (int)e.len;
            break;
        case K_NEWLINE: ed_insert(&e, "\n", 1); break;
        case 3: result = -2; break;                           /* Ctrl+C */
        case 4: if (!e.len) { result = -1; break; }           /* Ctrl+D */
            /* fallthrough */
        case K_DEL: if (e.pos < e.len) ed_delete(&e, e.pos, next_char(buf, e.len, e.pos)); break;
        case 127: case 8: if (e.pos) ed_delete(&e, prev_char(buf, e.pos), e.pos); break;
        case 1: case K_HOME: e.pos = 0; break;                /* Ctrl+A */
        case 5: case K_END: e.pos = e.len; break;             /* Ctrl+E */
        case 2: case K_LEFT: if (e.pos) e.pos = prev_char(buf, e.pos); break;
        case 6: case K_RIGHT: if (e.pos < e.len) e.pos = next_char(buf, e.len, e.pos); break;
        case K_WORD_LEFT: e.pos = word_start(buf, e.pos); break;
        case K_WORD_RIGHT: e.pos = word_end(buf, e.len, e.pos); break;
        case 11: e.len = e.pos; break;                        /* Ctrl+K */
        case 21: ed_delete(&e, 0, e.pos); break;              /* Ctrl+U */
        case 23: ed_delete(&e, word_start(buf, e.pos), e.pos); break; /* Ctrl+W */
        case 12: con_clear_screen(); e.cursor_row = 0; break; /* Ctrl+L */
        case 16: case K_UP:                                   /* Ctrl+P */
            if (hist > 0) {
                if (hist == history_n)
                    free(draft), draft = strndup(buf, e.len);
                ed_load(&e, history[--hist]);
            }
            break;
        case 14: case K_DOWN:                                 /* Ctrl+N */
            if (hist < history_n) {
                hist++;
                ed_load(&e, hist < history_n ? history[hist] : draft ? draft : "");
            }
            break;
        case '\t': ed_insert(&e, "    ", 4); break;
        case K_PASTE_BEGIN: paste = true; break;
        case K_PASTE_END: paste = false; break;
        default:
            if (c >= 32 && c < 256 && c != 127) {
                char s[4] = {(char)c};
                int n = utf8_len((unsigned char)c);
                for (int i = 1; i < n; i++)
                    s[i] = (char)read_byte();
                ed_insert(&e, s, (size_t)n);
            }
        }
        if (result == -3 && !paste)
            ed_refresh(&e);
    }
    e.pos = e.len;
    ed_refresh(&e);
    printf("%s\r\n", result == -2 ? "^C" : "");
    buf[e.len] = '\0';
    free(draft);
    fputs("\033[?2004l", stdout);
    fflush(stdout);
    tcsetattr(0, TCSAFLUSH, &saved_termios);
    termios_changed = false;
    return result;
}

/* ---- busy mode and status line ---- */

static struct sigaction saved_sigint;

static void on_sigint(int sig)
{
    (void)sig;
    con_interrupted = 1;
}

void con_busy_begin(void)
{
    struct sigaction sa = {0};
    sa.sa_handler = on_sigint;
    con_interrupted = 0;
    sigaction(SIGINT, &sa, &saved_sigint);
    if (con.tty_in) {
        struct termios t = saved_termios;
        t.c_lflag &= ~(tcflag_t)(ECHO | ICANON);
        tcsetattr(0, TCSANOW, &t);
        termios_changed = true;
    }
    if (con.tty_out)
        fputs("\033[?25l", stdout);
}

void con_busy_end(void)
{
    if (con.tty_in) {
        tcsetattr(0, TCSAFLUSH, &saved_termios); /* drops what was typed meanwhile */
        termios_changed = false;
    }
    if (con.tty_out)
        fputs("\033[?25h", stdout);
    fflush(stdout);
    sigaction(SIGINT, &saved_sigint, NULL);
}

void con_status(const char *fmt, ...)
{
    static const char *frames[] = {"⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"};
    static unsigned frame;
    va_list ap;
    if (!con.tty_out)
        return;
    va_start(ap, fmt);
    printf("\r\033[K  %s%s%s %s", sty(ST_CODE), frames[frame++ % 10], sty(ST_RESET),
           sty(ST_DIM));
    vprintf(fmt, ap);
    printf("%s", sty(ST_RESET));
    va_end(ap);
    fflush(stdout);
}

void con_status_clear(void)
{
    if (con.tty_out) {
        fputs("\r\033[K", stdout);
        fflush(stdout);
    }
}

/* ---- streaming Markdown with word wrap ----
 * Characters go to a word buffer (with the style codes between them), which
 * is printed when a space ends the word: on the line if it fits, else on the
 * next one, indented under the start of the paragraph or list item. */

#define MARGIN 2

static struct {
    bool raw, line_start, code_block, fence_line, heading, quote, bold, code, star;
    char pend[8]; /* line start not yet decided: "#", "-", "12.", "``" */
    int npend;
    char word[512];
    size_t wlen;
    int wwidth, col, indent, width;
} md;

static void flush_word(void)
{
    if (md.wwidth > 0 && md.col + md.wwidth > md.width && md.col > md.indent) {
        printf("\n%*s", md.indent, "");
        md.col = md.indent;
    }
    fwrite(md.word, 1, md.wlen, stdout);
    md.col += md.wwidth;
    md.wlen = 0, md.wwidth = 0;
}

static void word_add(const char *s, size_t n, int width)
{
    if (md.wlen + n > sizeof md.word)
        flush_word();
    memcpy(md.word + md.wlen, s, n);
    md.wlen += n, md.wwidth += width;
}

static void apply_style(void)
{
    const char *codes[] = {
        sty(ST_RESET), md.heading ? sty(ST_HEADING) : "", md.quote ? sty(ST_DIM) : "",
        md.bold ? sty(ST_BOLD) : "", md.code ? sty(ST_CODE) : "",
    };
    for (size_t i = 0; i < sizeof codes / sizeof codes[0]; i++)
        word_add(codes[i], strlen(codes[i]), 0);
}

static void put_text(const char *s, int n)
{
    int w = char_width(s, n);
    if (md.code_block || md.fence_line) {
        fwrite(s, 1, (size_t)n, stdout);
        md.col += w;
        return;
    }
    if (w == 2) /* CJK has no spaces: every wide character may break */
        flush_word();
    word_add(s, (size_t)n, w);
    if (w == 2 || md.wwidth > 40)
        flush_word();
}

static void put_marker(const char *sgr, const char *text, int width)
{
    printf("%s%s%s ", sty(sgr), text, sty(ST_RESET));
    md.col += width + 1;
    md.indent = md.col;
}

static void md_char(const char *s, int n);

/* Ends the undecided line start: its characters are ordinary text. */
static void replay(void)
{
    char p[sizeof md.pend];
    int n = md.npend;
    memcpy(p, md.pend, (size_t)n);
    md.npend = 0, md.line_start = false;
    for (int i = 0; i < n; i++)
        md_char(p + i, 1);
}

/* A character at the start of a line: block markers. Returns false if it
 * is ordinary text (after the pending characters were replayed). */
static bool line_start_char(const char *s, int n)
{
    char c = s[0];
    if (c == ' ' && !md.npend) {
        putchar(' ');
        md.col++;
        return true;
    }
    if (n > 1 || md.npend == (int)sizeof md.pend - 1) {
        replay();
        return false;
    }
    md.pend[md.npend++] = c;
    md.pend[md.npend] = '\0';
    const char *p = md.pend;
    int np = md.npend;
    size_t hashes = strspn(p, "#"), digits = strspn(p, "0123456789");
    if (!strncmp("```", p, (size_t)np)) {
        if (np == 3) {
            md.npend = 0, md.line_start = false;
            md.code_block = !md.code_block, md.fence_line = true;
            printf("%s%s```", sty(ST_RESET), sty(ST_DIM));
            md.col += 3;
        }
        return true;
    }
    if (md.code_block) {
        replay();
        return true;
    }
    if (hashes == (size_t)np && np <= 6)
        return true;
    if (np == 1 && strchr("-*+>", c))
        return true;
    if (digits == (size_t)np && np <= 3)
        return true;
    if (digits && digits == (size_t)np - 1 && c == '.')
        return true;
    md.npend = 0, md.line_start = false;
    if (hashes && hashes == (size_t)np - 1 && c == ' ') {
        md.heading = true;
        apply_style();
    } else if (np == 2 && c == ' ' && strchr("-*+", p[0])) {
        put_marker(ST_ACCENT, "•", 1);
    } else if (np == 2 && c == ' ' && p[0] == '>') {
        put_marker(ST_DIM, "│", 1);
        md.quote = true;
        apply_style();
    } else if (digits && digits == (size_t)np - 2 && p[np - 2] == '.' && c == ' ') {
        char number[8];
        snprintf(number, sizeof number, "%.*s", np - 1, p);
        put_marker(ST_ACCENT, number, np - 1);
    } else {
        md.npend = np;
        replay();
    }
    return true;
}

static void newline(void)
{
    flush_word();
    printf("%s\n%*s", sty(ST_RESET), MARGIN, "");
    md.col = md.indent = MARGIN;
    md.line_start = true;
    md.fence_line = md.heading = md.quote = md.bold = md.code = md.star = false;
    if (md.code_block)
        fputs(sty(ST_CODE), stdout);
}

static void md_char(const char *s, int n)
{
    char c = s[0];
    if (c == '\n') {
        if (md.npend)
            replay();
        if (md.star)
            md.star = false, put_text("*", 1);
        newline();
        return;
    }
    if (md.line_start && line_start_char(s, n))
        return;
    if (md.code_block || md.fence_line) {
        put_text(s, n);
        return;
    }
    if (md.star) {
        md.star = false;
        if (c == '*') {
            md.bold = !md.bold;
            apply_style();
            return;
        }
        put_text("*", 1);
    }
    if (c == '*')
        md.star = true;
    else if (c == '`')
        md.code = !md.code, apply_style();
    else if (c == ' ') {
        flush_word();
        if (md.col < md.width)
            putchar(' '), md.col++;
    } else
        put_text(s, n);
}

void md_begin(void)
{
    memset(&md, 0, sizeof md);
    md.raw = !con.tty_out;
    if (md.raw)
        return;
    int cols = con_columns() - 1;
    md.width = cols < 100 ? cols : 100;
    md.line_start = true;
    md.col = md.indent = MARGIN;
    printf("%*s", MARGIN, "");
}

void md_write(const char *text, size_t n)
{
    if (md.raw) {
        fwrite(text, 1, n, stdout);
        fflush(stdout);
        return;
    }
    for (size_t i = 0; i < n;) {
        int len = char_len(text + i, n - i);
        md_char(text + i, len);
        i += (size_t)len;
    }
    fflush(stdout);
}

void md_end(void)
{
    if (!md.raw) {
        if (md.npend)
            replay();
        if (md.star)
            put_text("*", 1);
        flush_word();
        fputs(sty(ST_RESET), stdout);
    }
    putchar('\n');
    fflush(stdout);
}
