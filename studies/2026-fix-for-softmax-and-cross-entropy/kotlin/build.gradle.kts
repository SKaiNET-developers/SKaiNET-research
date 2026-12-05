plugins {
    id("research.study")
}

study {
    mainClass.set("sk.ainet.research.softmaxfix.MainKt")
}

kotlin {
    sourceSets {
        jvmMain {
            dependencies {
                // E04 exports a traced operation to StableHLO.
                implementation("sk.ainet.core:skainet-compile-hlo")
            }
        }
    }
}
