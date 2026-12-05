package sk.ainet.research.kit.jvm

import sk.ainet.research.kit.Experiment
import sk.ainet.research.kit.ResultRecord
import sk.ainet.research.kit.RunContext
import java.nio.file.Files
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue

class StudyRunnerTest {

    private object Sample : Experiment {
        override val id = "E99"
        override val title = "a sample"
        override val mapsTo = "nothing"
        override fun run(context: RunContext): List<ResultRecord> = listOf(
            ResultRecord(id, "first", context.target, "fp32", values = mapOf("measured" to listOf(1.5f, -18f))),
            ResultRecord(id, "second", context.target, "fp32", seed = context.seeds.first(), values = mapOf("measured" to 3e-8)),
            ResultRecord(id, "narrow", context.target, "bf16", values = mapOf("measured" to 0.25)),
        )
    }

    @Test
    fun records_are_written_per_target_and_float_type_and_a_second_run_gives_the_same_files() {
        val study = Files.createTempDirectory("study")
        val writer = ResultWriter(study, "lib-0.0.0", mapOf("lib" to "0.0.0"))
        val runner = StudyRunner(writer, listOf(Sample)) { record ->
            record.copy(values = record.values + ("checked" to true))
        }
        val first = runner.run(listOf("E99")).associateWith { Files.readString(it) }
        val second = runner.run(emptyList()).associateWith { Files.readString(it) }
        assertEquals(first, second)

        val fp32 = study.resolve("results/E99/lib-0.0.0/jvm/fp32/records.jsonl")
        assertEquals(
            listOf(
                """{"experiment":"E99","case":"first","target":"jvm","floatType":"fp32","seed":null,"measured":[1.5,-18],"checked":true}""",
                """{"experiment":"E99","case":"second","target":"jvm","floatType":"fp32","seed":20261205,"measured":3e-8,"checked":true}""",
            ),
            Files.readAllLines(fp32),
        )
        assertTrue(Files.exists(study.resolve("results/E99/lib-0.0.0/jvm/bf16/records.jsonl")))
        val environment = Files.readString(study.resolve("results/E99/lib-0.0.0/jvm/environment.json"))
        assertTrue(""""versions":{"lib":"0.0.0"}""" in environment, environment)

        // What was written reads back as the same records.
        val read = Files.readAllLines(fp32).map { JsonReader.record(it) }
        assertEquals(listOf("first", "second"), read.map { it.case })
        assertEquals(20261205L, read[1].seed)
        assertEquals(listOf(1.5, -18L), read[0].values["measured"])
        assertEquals(Files.readAllLines(fp32), read.map { it.toJsonLine() })
        assertTrue(System.getProperty("user.name") !in environment || System.getProperty("user.name").length < 3, "no user name in the environment")
    }

    @Test
    fun an_unknown_experiment_is_an_error() {
        val runner = StudyRunner(ResultWriter(Files.createTempDirectory("study"), "set", emptyMap()), listOf(Sample))
        assertFailsWith<IllegalArgumentException> { runner.run(listOf("E01")) }
        assertFailsWith<IllegalArgumentException> { ResultWriter(Files.createTempDirectory("study"), "a/b", emptyMap()) }
    }

    @Test
    fun a_table_is_written_with_numbers_in_four_digits_of_tex_mathematics() {
        assertEquals("$3.046 \\cdot 10^{-8}$", LatexTable.number(3.0459958e-8))
        assertEquals("$-18$", LatexTable.number(-18f))
        assertEquals("$0$", LatexTable.number(0.0))
        assertEquals("$0.6931$", LatexTable.number(0.69314718))
        assertEquals("$1.523 \\cdot 10^{-8}$", LatexTable.number(1.5229979e-8f))
        assertEquals("$-4.596 \\cdot 10^{-8}$", LatexTable.number(-4.595504334917698e-8))
        assertEquals("$1.234 \\cdot 10^{7}$", LatexTable.number(12340000))
        val table = LatexTable(listOf("Quantity", "Measured", "Reference")).row("log_softmax[0]", 0f, -3.0459958e-8).row("loss", null, 1)
        assertEquals(
            "% Generated from results/x. Do not edit: run the experiment again.\n" +
                "\\begin{tabular}{lrr}\n\\toprule\nQuantity & Measured & Reference \\\\\n\\midrule\n" +
                "log\\_softmax[0] & $0$ & $-3.046 \\cdot 10^{-8}$ \\\\\nloss & -- & $1$ \\\\\n\\bottomrule\n\\end{tabular}\n",
            table.render("results/x"),
        )
    }

    @Test
    fun the_text_of_iree_run_module_is_read() {
        assertEquals(
            listOf(0.0, -18.0, -18.0, -0.693147, -0.693147, -25.6875),
            Iree.parseText("EXEC @logSoftmax\nresult[0]: hal.buffer_view\n2x3xbf16=[0 -18 -18][-0.693147 -0.693147 -25.6875]\n").toList(),
        )
        assertEquals(listOf(Double.NEGATIVE_INFINITY, 1.5e-8), Iree.parseText("2xf32=-inf 1.5E-08\n").toList())
    }

    @Test
    fun a_npy_file_of_half_floats_is_read() {
        val header = "{'descr': '<f2', 'fortran_order': False, 'shape': (3,), }".padEnd(53) + "\n"
        val bytes = java.io.ByteArrayOutputStream()
        bytes.write(byteArrayOf(0x93.toByte()) + "NUMPY".toByteArray() + byteArrayOf(1, 0, header.length.toByte(), 0))
        bytes.write(header.toByteArray())
        for (value in listOf(1f, -18f, 0.5f)) {
            val half = java.lang.Float.floatToFloat16(value).toInt()
            bytes.write(half and 0xFF); bytes.write((half shr 8) and 0xFF)
        }
        val file = Files.createTempFile("half", ".npy")
        Files.write(file, bytes.toByteArray())
        assertEquals(listOf(1.0, -18.0, 0.5), Iree.readNpy(file).toList())
    }

    @Test
    fun the_programs_of_iree_are_started_directly_and_the_text_is_the_fallback() {
        // Stand-ins for the two programs: the compiler copies its input, the runner refuses to write
        // a binary file (as IREE does for bf16) and prints its result as text.
        val bin = Files.createTempDirectory("iree-bin")
        fun program(name: String, body: String) {
            val file = bin.resolve(name)
            Files.writeString(file, "#!/bin/sh\n$body\n")
            file.toFile().setExecutable(true)
        }
        program("iree-compile", """if [ "${'$'}1" = "--version" ]; then echo "IREE compiler version 9.8.7 @ abc"; exit 0; fi
for a in "${'$'}@"; do last="${'$'}a"; done; cp "${'$'}3" "${'$'}last"""")
        program("iree-run-module", """for a in "${'$'}@"; do case "${'$'}a" in --output=*) echo "unsupported data encoding" >&2; exit 1;; esac; done
echo "EXEC @f"; echo "2xbf16=[0 -18]"""")

        val work = Files.createTempDirectory("iree-work")
        val iree = Iree(work, Iree.Programs(bin))
        assertEquals("9.8.7", iree.version)
        val module = iree.compile("f", "module {}")
        assertEquals("f.vmfb", module)
        assertEquals("module {}", Files.readString(work.resolve("f.vmfb")))
        assertEquals(listOf(0.0, -18.0), iree.run(module, "f", "2xbf16=1,2").toList())
    }
}
