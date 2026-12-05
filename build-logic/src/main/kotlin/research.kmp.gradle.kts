// Convention for Kotlin Multiplatform modules of this repository: the targets a study measures
// on, and kotlin.test on each of them.
//
// The targets are the ones the SKaiNET CPU backend is published for and that run on a
// developer machine or a CI runner without a device: JVM, JavaScript and WebAssembly on Node,
// native on macOS arm64 and Linux x64, and iOS in the simulator (on a Mac with Xcode).

plugins {
    id("org.jetbrains.kotlin.multiplatform")
}

kotlin {
    jvmToolchain(21)

    jvm()
    js {
        nodejs()
    }
    @OptIn(org.jetbrains.kotlin.gradle.ExperimentalWasmDsl::class)
    wasmJs {
        nodejs()
    }
    macosArm64()
    iosSimulatorArm64()
    linuxX64()

    sourceSets {
        commonTest {
            dependencies {
                implementation(kotlin("test"))
            }
        }
    }
}
