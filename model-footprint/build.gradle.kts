plugins {
    kotlin("jvm") version "2.4.10"
    application
}

// Same bytecode target as the core repo's CLIs: build with any recent JDK, run on 21+.
kotlin {
    compilerOptions { jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_21) }
}
java {
    sourceCompatibility = JavaVersion.VERSION_21
    targetCompatibility = JavaVersion.VERSION_21
}

repositories {
    mavenLocal()
    mavenCentral()
}

val skainetVersion: String by project

dependencies {
    implementation("org.jetbrains.kotlinx:kotlinx-cli:0.3.6")
    implementation("sk.ainet.core:skainet-lang-core:$skainetVersion")
    implementation("sk.ainet.core:skainet-io-core:$skainetVersion")
    implementation("sk.ainet.core:skainet-io-gguf:$skainetVersion")
    implementation("sk.ainet.core:skainet-io-safetensors:$skainetVersion")
    implementation("sk.ainet.core:skainet-io-onnx:$skainetVersion")

    testImplementation(kotlin("test"))
}

application {
    mainClass.set("sk.ainet.research.footprint.ModelFootprintKt")
    // the table uses · ✔ ✘ ← — print them as UTF-8 regardless of the terminal locale
    applicationDefaultJvmArgs = listOf("-Dstdout.encoding=UTF-8", "-Dstderr.encoding=UTF-8", "-Dfile.encoding=UTF-8")
}

tasks.test { useJUnitPlatform() }
