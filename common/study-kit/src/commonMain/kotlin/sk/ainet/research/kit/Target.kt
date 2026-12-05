package sk.ainet.research.kit

/**
 * The name of the target this code was compiled for: `jvm`, `js`, `wasmJs`, `macosArm64`,
 * `iosSimulatorArm64`, `linuxX64`. It is written into every result record. The float arithmetic of one Kotlin source
 * is not the same on every target, which is one of the things a study measures.
 */
public expect val currentTarget: String
