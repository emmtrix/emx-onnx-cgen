from __future__ import annotations

import textwrap

from emx_onnx_cgen.codegen.c_emitter import _format_c_indentation


def _format(source: str) -> str:
    return _format_c_indentation(textwrap.dedent(source).strip("\n"))


def _expected(source: str) -> str:
    return textwrap.dedent(source).strip("\n")


def test_reindents_by_braces() -> None:
    assert (
        _format("""
        void f(void) {
        for (int i = 0; i < 2; i++) {
        x += i;
        }
        }
        """)
        == _expected("""
        void f(void) {
            for (int i = 0; i < 2; i++) {
                x += i;
            }
        }
        """)
    )


def test_braceless_bodies_are_indented_one_level() -> None:
    assert (
        _format("""
        bool f(int a, int b) {
        if (a < 0)
        return false;
        for (int k = 0; k < b; k++)
        if (k == a)
        return true;
        while (a > b)
        a--;
        return a == b;
        }
        """)
        == _expected("""
        bool f(int a, int b) {
            if (a < 0)
                return false;
            for (int k = 0; k < b; k++)
                if (k == a)
                    return true;
            while (a > b)
                a--;
            return a == b;
        }
        """)
    )


def test_braceless_else_and_else_if() -> None:
    assert (
        _format("""
        if (a)
        x = 1;
        else if (b)
        x = 2;
        else
        x = 3;
        y = x;
        """)
        == _expected("""
        if (a)
            x = 1;
        else if (b)
            x = 2;
        else
            x = 3;
        y = x;
        """)
    )


def test_braceless_body_with_block_and_multiline_condition() -> None:
    assert (
        _format("""
        if (a)
        for (int i = 0; i < n; i++) {
        x += i;
        }
        if (n > 1 && (cp < 0x800u
        || cp > 0x10FFFF))
        return false;
        done();
        """)
        == _expected("""
        if (a)
            for (int i = 0; i < n; i++) {
                x += i;
            }
        if (n > 1 && (cp < 0x800u
            || cp > 0x10FFFF))
            return false;
        done();
        """)
    )


def test_brace_on_own_line_opens_the_pending_body() -> None:
    assert (
        _format("""
        if (a)
        {
        x = 1;
        }
        y = 2;
        """)
        == _expected("""
        if (a)
        {
            x = 1;
        }
        y = 2;
        """)
    )


def test_bare_block_keeps_its_level() -> None:
    assert (
        _format("""
        x = 1;
        {
        int t = x;
        }
        """)
        == _expected("""
        x = 1;
        {
            int t = x;
        }
        """)
    )


def test_block_comment_continuation_lines_keep_the_star_aligned() -> None:
    assert (
        _format("""
        void f(void) {
        /* first line (with an open paren {
        * second: don't count ( or {
        */
        x = 1;
        }
        """)
        == _expected("""
        void f(void) {
            /* first line (with an open paren {
             * second: don't count ( or {
             */
            x = 1;
        }
        """)
    )


def test_preprocessor_lines_and_blank_lines() -> None:
    assert (
        _format("""
        void f(void) {
        #if A
        x = 1;

        #endif
        }
        """)
        == _expected("""
        void f(void) {
        #if A
            x = 1;

        #endif
        }
        """)
    )
