package sk.ainet.research.softmaxfix

import sk.ainet.research.kit.Experiment
import sk.ainet.research.kit.ResultRecord
import sk.ainet.research.kit.RunContext
import java.nio.file.Files
import java.nio.file.Path
import java.util.concurrent.TimeUnit

/**
 * What a C compiler does to the fixed form of log-softmax.
 *
 * `native/log_softmax_forms.c` has four forms of the same row computation and runs the margin
 * sweep of [E02MarginSweep] with each. This experiment compiles that one source with several
 * sets of options and records, per form and set of options, the entry of the largest logit of
 * every row.
 *
 * The native kernel of SKaiNET is compiled with `-ffast-math`. That option allows a compiler to
 * regroup additions, and `(x − max) − log1p(s)` regrouped as `x − (max + log1p(s))` is exactly
 * zero at the largest logit again.
 *
 * No SKaiNET code runs here: the subject is the compiler. It needs a C compiler (`cc`, or the
 * one named by the environment variable `CC`) and runs only when it is named.
 */
class E14Compiler(private val source: Path, private val workDirectory: Path) : Experiment {
    override val id: String = ID
    override val title: String = "The fixed form of log-softmax under a C compiler, with and without fast-math"
    override val mapsTo: String = "Not in the paper; hypothesis H3"

    /** The sets of options, from none to the full fast-math. */
    private val optionSets: List<List<String>> = listOf(
        listOf("-O0"),
        listOf("-O2"),
        listOf("-O3"),
        // The part of fast-math that allows regrouping, without the rest.
        listOf("-O3", "-fassociative-math", "-fno-signed-zeros", "-fno-trapping-math"),
        listOf("-O3", "-ffast-math"),
    )

    override fun run(context: RunContext): List<ResultRecord> {
        Files.createDirectories(workDirectory)
        val compiler = System.getenv("CC")?.takeIf { it.isNotBlank() } ?: "cc"
        val versionLine = execute(listOf(compiler, "--version")).lineSequence().first().trim()
        val target = "c-" + compilerName(versionLine) + "-" + System.getProperty("os.arch")

        return optionSets.flatMap { options ->
            val binary = workDirectory.resolve("log_softmax_forms" + options.joinToString("") { it.replace(Regex("[^A-Za-z0-9]"), "_") })
            execute(listOf(compiler) + options + listOf("-o", binary.toString(), source.toString(), "-lm"))
            execute(listOf(binary.toString())).lineSequence().filter { it.isNotBlank() }.map { line ->
                val words = line.trim().split(' ')
                val bits = IntArray(words.size - 1) { words[it + 1].toLong(16).toInt() }
                check(bits.size == E02MarginSweep.gaps.size) { "${words[0]}: ${bits.size} rows, expected ${E02MarginSweep.gaps.size}" }
                ResultRecord(
                    experiment = id,
                    case = words[0] + " " + options.joinToString(" "),
                    target = target,
                    floatType = "fp32",
                    values = mapOf(
                        "form" to words[0],
                        "options" to options.joinToString(" "),
                        "compiler" to versionLine,
                        "gaps" to E02MarginSweep.gaps,
                        "measured" to FloatArray(bits.size) { Float.fromBits(bits[it]) },
                        "measuredBits" to bits,
                    ),
                )
            }.toList()
        }
    }

    private fun execute(command: List<String>): String {
        val process = ProcessBuilder(command).redirectErrorStream(true).start()
        val output = process.inputStream.bufferedReader().readText()
        check(process.waitFor(5, TimeUnit.MINUTES) && process.exitValue() == 0) { "${command.take(6)} failed:\n${output.takeLast(2000)}" }
        return output
    }

    companion object {
        const val ID: String = "E14"

        /** `apple-clang-21.0.0`, `gcc-13.3.0`, `clang-18.1.3` from the first line of `--version`. */
        fun compilerName(versionLine: String): String {
            val lower = versionLine.lowercase()
            val family = when {
                "clang" in lower -> if ("apple" in lower) "apple-clang" else "clang"
                "gcc" in lower || "free software foundation" in lower -> "gcc"
                else -> lower.substringBefore(' ').replace(Regex("[^a-z0-9]"), "")
            }
            // gcc prints its distribution's version in brackets first: take the last x.y.z.
            val version = Regex("""\d+\.\d+(\.\d+)?""").findAll(lower.replace(Regex("""\([^)]*\)"""), " ")).lastOrNull()?.value ?: "unknown"
            return "$family-$version"
        }
    }
}
