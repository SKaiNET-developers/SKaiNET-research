package sk.ainet.research.kit

import kotlin.experimental.ExperimentalNativeApi

@OptIn(ExperimentalNativeApi::class)
public actual val currentTarget: String = run {
    val os = when (Platform.osFamily) {
        OsFamily.MACOSX -> "macos"
        OsFamily.LINUX -> "linux"
        else -> Platform.osFamily.name.lowercase()
    }
    val cpu = when (Platform.cpuArchitecture) {
        CpuArchitecture.ARM64 -> "Arm64"
        CpuArchitecture.X64 -> "X64"
        else -> Platform.cpuArchitecture.name
    }
    os + cpu
}
