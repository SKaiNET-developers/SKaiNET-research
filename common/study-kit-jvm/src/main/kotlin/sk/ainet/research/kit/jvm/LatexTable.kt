package sk.ainet.research.kit.jvm

import java.nio.file.Files
import java.nio.file.Path
import java.util.Locale

/**
 * A table of a paper, written from results. A paper includes the file with `\input`; no number
 * in a paper is typed by hand.
 *
 * The file holds a `tabular` environment with `booktabs` rules. A number is written in TeX
 * mathematics by [number]; text is escaped.
 *
 * @param columns the column headings
 * @param alignment one of `l`, `c`, `r` per column, by default left for the first and right for the rest
 */
public class LatexTable(
    private val columns: List<String>,
    private val alignment: String = "l" + "r".repeat((columns.size - 1).coerceAtLeast(0)),
) {
    private val rows = mutableListOf<List<String>>()

    init {
        require(alignment.length == columns.size) { "One alignment letter per column: '$alignment' for ${columns.size}" }
    }

    /** A row; a cell is a `Number` (formatted by [number]), null (a dash), [Tex] (taken as it is) or text (escaped). */
    public fun row(vararg cells: Any?): LatexTable {
        require(cells.size == columns.size) { "A row has ${columns.size} cells, got ${cells.size}" }
        rows += cells.map { cell ->
            when (cell) {
                null -> "--"
                is Tex -> cell.source
                is Number -> number(cell)
                else -> escape(cell.toString())
            }
        }
        return this
    }

    public fun render(source: String): String = buildString {
        append("% Generated from $source. Do not edit: run the experiment again.\n")
        append("\\begin{tabular}{$alignment}\n\\toprule\n")
        append(columns.joinToString(" & ") { escape(it) }).append(" \\\\\n\\midrule\n")
        for (row in rows) append(row.joinToString(" & ")).append(" \\\\\n")
        append("\\bottomrule\n\\end{tabular}\n")
    }

    /** Writes the table; [source] names the result file it was made from, for the comment in the first line. */
    public fun write(file: Path, source: String) {
        Files.createDirectories(file.parent)
        Files.writeString(file, render(source))
    }

    /** A cell that is TeX source already, for example `$-\\infty$`; it is not escaped. */
    public class Tex(public val source: String)

    public companion object {
        /**
         * Four significant digits in TeX mathematics, as a paper prints a measurement:
         * `$3.046 \\cdot 10^{-8}$`, `$-18$`, `$0$`. It needs no package.
         */
        public fun number(value: Number): String {
            val d = value.toDouble()
            if (d.isNaN()) return "NaN"
            if (d.isInfinite()) return if (d > 0) "$\\infty$" else "$-\\infty$"
            if (d == 0.0) return "$0$"
            val magnitude = kotlin.math.abs(d)
            if (magnitude >= 1e-3 && magnitude < 1e5) {
                val plain = String.format(Locale.ROOT, "%.4g", d)
                if ('e' !in plain) return "$" + (if ('.' in plain) plain.trimEnd('0').trimEnd('.') else plain) + "$"
            }
            // 3.046e-08 → 3.046 · 10^{-8}
            val (mantissa, exponent) = String.format(Locale.ROOT, "%.3e", d).split('e')
            return "$" + mantissa + " \\cdot 10^{" + exponent.toInt() + "}$"
        }

        public fun escape(text: String): String = buildString {
            for (c in text) {
                when (c) {
                    '&', '%', '$', '#', '_', '{', '}' -> append('\\').append(c)
                    '\\' -> append("\\textbackslash{}")
                    '~' -> append("\\textasciitilde{}")
                    '^' -> append("\\textasciicircum{}")
                    else -> append(c)
                }
            }
        }
    }
}
