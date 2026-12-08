library(coloc)

cat("=== ACOT1 LIVER-TRIGLYCERIDE COLOCALIZATION ===\n")

d <- read.delim(
    "ACOT1_Liver_TG_harmonized_verified.tsv",
    stringsAsFactors=FALSE
)

stopifnot(
    nrow(d) > 0,
    !anyDuplicated(d$rsid),
    !anyDuplicated(d$position),
    all(d$se_exposure > 0),
    all(d$se_outcome > 0),
    all(is.finite(d$beta_exposure)),
    all(is.finite(d$beta_outcome))
)

cat("\nMatched SNPs:", nrow(d), "\n")

cat("\n=== COORDINATE AUDIT ===\n")

offset <- d$POS_b37 - d$position

print(summary(offset))

cat("\nCorrelation between genomic positions:",
    cor(d$position, d$POS_b37,
        method="spearman"), "\n")

# Both outcomes are normalized quantitative traits.
# Unit phenotype standard deviations are used as
# preliminary assumptions and varied below.

D1 <- list(
    beta=d$beta_exposure,
    varbeta=d$se_exposure^2,
    snp=d$rsid,
    position=d$position,
    type="quant",
    sdY=1
)

D2 <- list(
    beta=d$beta_outcome,
    varbeta=d$se_outcome^2,
    snp=d$rsid,
    position=d$position,
    type="quant",
    sdY=1
)

cat("\n=== DATASET VALIDATION ===\n")

check_dataset(D1)
check_dataset(D2)

cat("\n=== PRIMARY EXPLORATORY COLOCALIZATION ===\n")

res <- coloc.abf(
    dataset1=D1,
    dataset2=D2,
    p1=1e-4,
    p2=1e-4,
    p12=1e-5
)

print(res$summary)

primary <- data.frame(
    Parameter=names(res$summary),
    Value=as.numeric(res$summary)
)

write.table(
    primary,
    "Table_ACOT1_Liver_TG_coloc_summary.tsv",
    sep="\t",
    row.names=FALSE,
    quote=FALSE
)

write.table(
    res$results,
    "Table_ACOT1_Liver_TG_coloc_SNP_results.tsv",
    sep="\t",
    row.names=FALSE,
    quote=FALSE
)

cat("\n=== PRIOR SENSITIVITY ANALYSIS ===\n")

priors <- expand.grid(
    p1=c(1e-5,1e-4),
    p2=c(1e-5,1e-4),
    p12=c(1e-7,1e-6,1e-5)
)

priors <- priors[
    priors$p12 < pmin(priors$p1, priors$p2),
]

rows <- list()

for (i in seq_len(nrow(priors))) {

    a <- priors[i,]

    invisible(capture.output(
        fit <- coloc.abf(
            D1,
            D2,
            p1=a$p1,
            p2=a$p2,
            p12=a$p12
        )
    ))

    s <- fit$summary

    rows[[i]] <- data.frame(
        p1=a$p1,
        p2=a$p2,
        p12=a$p12,
        H0=unname(s["PP.H0.abf"]),
        H1=unname(s["PP.H1.abf"]),
        H2=unname(s["PP.H2.abf"]),
        H3=unname(s["PP.H3.abf"]),
        H4=unname(s["PP.H4.abf"])
    )
}

prior_results <- do.call(rbind, rows)

print(prior_results, digits=5)

write.table(
    prior_results,
    "Table_ACOT1_Liver_TG_coloc_prior_sensitivity.tsv",
    sep="\t",
    row.names=FALSE,
    quote=FALSE
)

cat("\n=== PHENOTYPE SCALE SENSITIVITY ===\n")

scales <- expand.grid(
    exposure_sd=c(0.8,1,1.2),
    outcome_sd=c(0.8,1,1.2)
)

scale_rows <- list()

for (i in seq_len(nrow(scales))) {

    A <- D1
    B <- D2

    A$sdY <- scales$exposure_sd[i]
    B$sdY <- scales$outcome_sd[i]

    invisible(capture.output(
        fit <- coloc.abf(
            A,B,
            p1=1e-4,
            p2=1e-4,
            p12=1e-5
        )
    ))

    s <- fit$summary

    scale_rows[[i]] <- data.frame(
        exposure_sd=A$sdY,
        outcome_sd=B$sdY,
        H0=unname(s["PP.H0.abf"]),
        H1=unname(s["PP.H1.abf"]),
        H2=unname(s["PP.H2.abf"]),
        H3=unname(s["PP.H3.abf"]),
        H4=unname(s["PP.H4.abf"])
    )
}

scale_results <- do.call(rbind, scale_rows)

print(scale_results, digits=5)

write.table(
    scale_results,
    "Table_ACOT1_Liver_TG_coloc_scale_sensitivity.tsv",
    sep="\t",
    row.names=FALSE,
    quote=FALSE
)

cat("\n=== GENERATING LOCUS ASSOCIATION FIGURE ===\n")

lead_x <- which.min(d$p_exposure)
lead_y <- which.min(d$p_outcome)

png(
    "Figure_ACOT1_Liver_TG_locus.png",
    width=2400,
    height=2000,
    res=300
)

par(
    mfrow=c(2,1),
    mar=c(4,4,3,1)
)

plot(
    d$position/1e6,
    -log10(pmax(d$p_exposure,1e-300)),
    pch=16,
    cex=0.5,
    col="#4477AA",
    xlab="Chromosome 14 position (GRCh38, Mb)",
    ylab=expression(-log[10](P)),
    main="ACOT1 expression in GTEx liver"
)

abline(
    v=d$position[lead_x]/1e6,
    lty=2
)

points(
    d$position[lead_x]/1e6,
    -log10(d$p_exposure[lead_x]),
    pch=19,
    col="firebrick",
    cex=1.3
)

plot(
    d$position/1e6,
    -log10(pmax(d$p_outcome,1e-300)),
    pch=16,
    cex=0.5,
    col="#228833",
    xlab="Chromosome 14 position (GRCh38, Mb)",
    ylab=expression(-log[10](P)),
    main="GLGC European triglycerides"
)

abline(
    v=d$position[lead_x]/1e6,
    lty=2
)

points(
    d$position[lead_y]/1e6,
    -log10(d$p_outcome[lead_y]),
    pch=19,
    col="firebrick",
    cex=1.3
)

dev.off()

cat("\n=== GENERATING POSTERIOR FIGURE ===\n")

pp <- as.numeric(res$summary[
    paste0("PP.H",0:4,".abf")
])

png(
    "Figure_ACOT1_Liver_TG_coloc_posterior.png",
    width=2000,
    height=1500,
    res=300
)

bp <- barplot(
    pp,
    names.arg=paste0("H",0:4),
    ylim=c(0,1.1),
    col="#4477AA",
    ylab="Posterior probability",
    main="Exploratory ACOT1 colocalization"
)

text(
    bp,
    pp+0.035,
    labels=sprintf("%.3f",pp),
    cex=0.9
)

dev.off()

cat("\n=== SESSION INFORMATION ===\n")

print(sessionInfo())

cat("\n=== EXPLORATORY COLOCALIZATION COMPLETE ===\n")
