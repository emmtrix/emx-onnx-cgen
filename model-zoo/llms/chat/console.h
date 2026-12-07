/* Terminal front end of the chat bot: styles, a line editor with history,
 * a busy mode (no echo, Ctrl+C sets a flag), a status line and a streaming
 * Markdown renderer with word wrap.  Plain POSIX (termios), no libraries. */
#ifndef CONSOLE_H
#define CONSOLE_H

#include <signal.h>
#include <stdbool.h>
#include <stddef.h>

struct console {
    bool tty_in, tty_out, color;
};
extern struct console con;
extern volatile sig_atomic_t con_interrupted;

/* SGR parameters for sty() */
#define ST_RESET "0"
#define ST_BOLD "1"
#define ST_DIM "2"
#define ST_USER "1;32"
#define ST_ACCENT "1;36"
#define ST_CODE "36"
#define ST_HEADING "1;35"
#define ST_ERROR "1;31"

void con_init(bool no_color);
const char *sty(const char *sgr); /* "\033[<sgr>m", or "" without color */
int con_columns(void);
void con_title(const char *title);
void con_clear_screen(void);
void con_note(const char *sgr, const char *fmt, ...); /* a styled line, indented */

/* Reads a line into buf (UTF-8, may contain '\n' for multi-line input).
 * Returns its length, -1 at end of input, -2 if Ctrl+C cancelled it. */
int con_readline(const char *prompt, int prompt_width, char *buf, size_t cap);
void con_history_add(const char *line);
void con_history_load(const char *path);
void con_history_save(const char *path);

void con_busy_begin(void); /* echo off, Ctrl+C -> con_interrupted */
void con_busy_end(void);
void con_status(const char *fmt, ...); /* spinner line, replaced by the next */
void con_status_clear(void);

/* The assistant's answer: Markdown (bold, `code`, fences, headings, lists,
 * quotes) rendered with colors and wrapped at the terminal width.  Raw text
 * when stdout is no terminal. */
void md_begin(void);
void md_write(const char *text, size_t n);
void md_end(void);

#endif
