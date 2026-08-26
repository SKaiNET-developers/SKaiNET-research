package sk.ainet.research.footprint

import java.io.ByteArrayOutputStream
import java.io.File
import java.io.PrintStream
import kotlin.test.Test
import kotlin.test.assertContains
import kotlin.test.assertEquals

/**
 * #1169: the CLI end to end through the testable [runPlan] seam — format dispatch, the
 * weights-only caveat for formats without architecture metadata, and the fit verdict that is the
 * tool's whole point: "will this model fit in ~2.1 GB usable RAM?", answered from the header in
 * seconds.
 */
class SkainetPlanCliTest {

    private data class Run(val code: Int, val out: String, val err: String)

    private fun run(vararg args: String): Run {
        val out = ByteArrayOutputStream()
        val err = ByteArrayOutputStream()
        val code = runPlan(arrayOf(*args), PrintStream(out, true, Charsets.UTF_8), PrintStream(err, true, Charsets.UTF_8))
        return Run(code, out.toString(Charsets.UTF_8), err.toString(Charsets.UTF_8))
    }

    /** A minimal safetensors file: one 512 MiB F32 weight (header only — payload is not written). */
    private fun safetensorsFixture(weightBytes: Long): File {
        val json = """{"model.weight":{"dtype":"F32","shape":[${weightBytes / 4}],"data_offsets":[0,$weightBytes]}}"""
        val header = json.encodeToByteArray()
        val f = File.createTempFile("plan_cli", ".safetensors")
        f.deleteOnExit()
        f.outputStream().use { s ->
            var len = header.size.toLong()
            repeat(8) { s.write((len and 0xFF).toInt()); len = len shr 8 }
            s.write(header)
            // The payload is deliberately absent: the planner must never read it.
        }
        return f
    }

    @Test
    fun edgeProfileVerdictFitsWithinUsableRam() {
        val f = safetensorsFixture(512L * 1024 * 1024) // 512 MiB of weights
        val r = run(f.absolutePath, "--profile", "edge", "--budget", "2.1G")
        assertEquals(0, r.code, r.out + r.err)
        assertContains(r.out, "weights only")
        assertContains(r.out, "profile edge")
        assertContains(r.out, "✔ fits")
    }

    @Test
    fun edgeProfileVerdictRefusesOversizedModel() {
        val f = safetensorsFixture(3L * 1024 * 1024 * 1024) // 3 GiB of weights
        val r = run(f.absolutePath, "--profile", "edge", "--budget", "2.1G")
        assertEquals(1, r.code, r.out + r.err)
        assertContains(r.out, "✘ does not fit")
    }

    @Test
    fun edgeProfileSubtractsNothingFromTheBudget() {
        // 2.0 GiB of weights vs 2.1G usable: fits ONLY if the profile keeps its zero reserve.
        // (MOBILE_2GB would subtract 700 MB and refuse.)
        val f = safetensorsFixture(2L * 1024 * 1024 * 1024)
        val edge = run(f.absolutePath, "--profile", "edge", "--budget", "2.1G")
        assertEquals(0, edge.code, edge.out + edge.err)
        val mobile = run(f.absolutePath, "--profile", "mobile", "--budget", "2.1G")
        assertEquals(1, mobile.code, "mobile's 700 MB reserve must refuse what edge accepts")
    }

    @Test
    fun unknownExtensionIsRefusedWithExitCode2() {
        val f = File.createTempFile("plan_cli", ".bin")
        f.deleteOnExit()
        f.writeBytes(ByteArray(16))
        val r = run(f.absolutePath)
        assertEquals(2, r.code)
        assertContains(r.err, "unrecognized model format")
    }

    @Test
    fun missingFileIsExitCode2() {
        val r = run("/nonexistent/model.gguf")
        assertEquals(2, r.code)
        assertContains(r.err, "file not found")
    }
}
