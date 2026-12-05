package sk.ainet.research.kit.jvm

import java.nio.file.Files
import java.nio.file.Path
import java.util.concurrent.TimeUnit

/**
 * What a result was measured on and with. It names the machine by its processor and operating
 * system, not by a host name, a user or a path.
 */
public object Environment {

    public fun describe(versions: Map<String, String>): Map<String, Any?> {
        val fields = LinkedHashMap<String, Any?>()
        fields["versions"] = versions.toSortedMap()
        fields["commit"] = command("git", "rev-parse", "HEAD")
        // True when the working tree differs from the commit: such a result is not reproducible from it.
        fields["uncommittedChanges"] = command("git", "status", "--porcelain")?.isNotEmpty()
        fields["os"] = System.getProperty("os.name")
        fields["osVersion"] = System.getProperty("os.version")
        fields["architecture"] = System.getProperty("os.arch")
        fields["processor"] = processor()
        fields["processors"] = Runtime.getRuntime().availableProcessors()
        fields["javaVersion"] = System.getProperty("java.version")
        fields["javaVendor"] = System.getProperty("java.vendor")
        return fields
    }

    private fun processor(): String? {
        val cpuInfo = Path.of("/proc/cpuinfo")
        if (Files.isReadable(cpuInfo)) {
            Files.readAllLines(cpuInfo).firstOrNull { it.startsWith("model name") }
                ?.substringAfter(':')?.trim()?.let { return it }
        }
        return command("sysctl", "-n", "machdep.cpu.brand_string")
    }

    /** The trimmed output of a command, or null when it is missing, fails or takes too long. */
    private fun command(vararg words: String): String? = try {
        val process = ProcessBuilder(*words).redirectErrorStream(true).start()
        val text = process.inputStream.bufferedReader().readText().trim()
        if (process.waitFor(10, TimeUnit.SECONDS) && process.exitValue() == 0) text else null
    } catch (_: Exception) {
        null
    }
}
