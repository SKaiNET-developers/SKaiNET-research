plugins {
    id("research.kmp")
}

// The SKaiNET version this study measures with. `-PskainetVersion=…` overrides it, to measure the
// same experiments with another release; the version is written into every environment.json.
val skainetVersion: String = providers.gradleProperty("skainetVersion").orNull ?: libs.versions.skainet.get()

kotlin {
    sourceSets {
        commonMain {
            dependencies {
                implementation(project(":common:study-kit"))
                implementation(project.dependencies.platform("sk.ainet:skainet-bom:$skainetVersion"))
                implementation(libs.skainet.lang.core)
                implementation(libs.skainet.compile.core)
                implementation(libs.skainet.compile.dag)
                implementation(libs.skainet.backend.cpu)
            }
        }
        jvmMain {
            dependencies {
                implementation(project(":common:study-kit-jvm"))
                implementation(project(":common:oracle"))
            }
        }
    }
}

// ./gradlew :studies:2026-barron-softmax-fix:run --args="E01"
// Runs experiments on the JVM and writes results/ and paper/generated/ of the study.
tasks.register<JavaExec>("run") {
    group = "study"
    description = "Runs the experiments of this study on the JVM and writes their results."
    val jvmMain = kotlin.jvm().compilations.getByName("main")
    classpath = files(jvmMain.output.allOutputs, jvmMain.runtimeDependencyFiles)
    mainClass.set("sk.ainet.research.barron2026.MainKt")
    workingDir = projectDir.parentFile
    systemProperty("skainet.version", skainetVersion)
}
