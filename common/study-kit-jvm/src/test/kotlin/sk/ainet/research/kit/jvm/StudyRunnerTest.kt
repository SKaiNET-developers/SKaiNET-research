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
        val runner = StudyRunner(study, listOf(Sample), mapOf("skainet" to "0.0.0")) { record ->
            record.copy(values = record.values + ("checked" to true))
        }
        val first = runner.run(arrayOf("E99")).associateWith { Files.readString(it) }
        val second = runner.run(emptyArray()).associateWith { Files.readString(it) }
        assertEquals(first, second)

        val fp32 = study.resolve("results/E99/jvm/fp32/records.jsonl")
        assertEquals(
            listOf(
                """{"experiment":"E99","case":"first","target":"jvm","floatType":"fp32","seed":null,"measured":[1.5,-18],"checked":true}""",
                """{"experiment":"E99","case":"second","target":"jvm","floatType":"fp32","seed":20261205,"measured":3e-8,"checked":true}""",
            ),
            Files.readAllLines(fp32),
        )
        assertTrue(Files.exists(study.resolve("results/E99/jvm/bf16/records.jsonl")))
        val environment = Files.readString(study.resolve("results/E99/jvm/environment.json"))
        assertTrue(""""versions":{"skainet":"0.0.0"}""" in environment, environment)
        assertTrue(System.getProperty("user.name") !in environment || System.getProperty("user.name").length < 3, "no user name in the environment")
    }

    @Test
    fun an_unknown_experiment_is_an_error() {
        val runner = StudyRunner(Files.createTempDirectory("study"), listOf(Sample), emptyMap())
        assertFailsWith<IllegalArgumentException> { runner.run(arrayOf("E01")) }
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
}
