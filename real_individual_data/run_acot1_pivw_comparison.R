library(mr.pivw)

out <- "results/real_federated/paper_real_mr"

d <- read.delim(
    file.path(out, "Table_real_mr_analysis_input.tsv")
)

d <- d[order(d$instrument_index), ]

bx <- d$beta_exposure_Huber
by <- d$beta_outcome
sy <- d$se_outcome

stopifnot(
    length(bx) == 3,
    all(is.finite(bx)),
    all(is.finite(by)),
    all(is.finite(sy)),
    all(sy > 0)
)

stopifnot(
    as.character(packageVersion("mr.pivw")) == "0.1.3"
)

eps <- c(0.5, 1, 2, 5, 10)

# Previously calibrated real-data noise SDs.
sigma <- c(
    2.568521,
    1.346698,
    0.711007,
    0.312409,
    0.172482
)

w <- 1 / sy^2

reference <- sum(w * bx * by) / sum(w * bx^2)

n_draws <- 200000L

set.seed(20261206)

results <- list()

weighted_sum <- function(B, weights) {
    drop(B %*% weights)
}

metrics <- function(x, ref) {

    x <- x[is.finite(x)]

    if (!length(x)) {
        return(c(
            median = NA_real_,
            RMSE = NA_real_,
            median_abs_error = NA_real_
        ))
    }

    c(
        median = median(x),
        RMSE = sqrt(mean((x-ref)^2)),
        median_abs_error = median(abs(x-ref))
    )
}

for (k in seq_along(eps)) {

    cat("\nEvaluating epsilon =", eps[k], "\n")

    s <- sigma[k]
    vx <- s^2

    B <- matrix(
        rnorm(n_draws * length(bx)),
        nrow = n_draws
    ) * s

    B <- sweep(B, 2, bx, "+")

    # Conventional IVW.
    mu1 <- weighted_sum(B, w * by)
    den <- weighted_sum(B^2, w)

    ivw <- mu1 / den

    # Debiased IVW.
    mu2 <- weighted_sum(B^2 - vx, w)

    divw <- mu1 / mu2

    # Published pIVW formula, lambda = 1.
    v2 <- weighted_sum(
        4 * (B^2 - vx) * vx + 2 * vx^2,
        w^2
    )

    v12 <- weighted_sum(
        B,
        2 * w^2 * by * vx
    )

    radicand <- mu2^2 / 4 + v2

    mu2p <- suppressWarnings(
        mu2 / 2 + sign(mu2) * sqrt(radicand)
    )

    mu1p <- mu1 + (v12 / v2) * (mu2p - mu2)

    pivw <- mu1p / mu2p

    # Cross-check against the published R package.
    checks <- unique(round(
        seq(1, n_draws, length.out = 100)
    ))

    matched <- 0L

    for (i in checks) {

        fit <- tryCatch(
            suppressWarnings(
                mr.pivw::mr_pivw(
                    Bx = B[i, ],
                    Bxse = rep(s, length(bx)),
                    By = by,
                    Byse = sy,
                    lambda = 1,
                    over.dispersion = FALSE,
                    delta = 0,
                    Boot.Fieller = FALSE
                )
            ),
            error = function(e) NULL
        )

        package_estimate <- if (is.null(fit)) {
            NA_real_
        } else {
            fit@Estimate
        }

        if (
            !is.finite(package_estimate) &&
            !is.finite(pivw[i])
        ) {
            matched <- matched + 1L

        } else if (
            is.finite(package_estimate) &&
            is.finite(pivw[i])
        ) {

            stopifnot(
                isTRUE(all.equal(
                    package_estimate,
                    pivw[i],
                    tolerance = 1e-8
                ))
            )

            matched <- matched + 1L

        } else {

            stop(
                paste(
                    "Package validity mismatch:",
                    eps[k], i
                )
            )
        }
    }

    stopifnot(matched == length(checks))

    valid <- (
        is.finite(ivw) &
        is.finite(divw) &
        is.finite(pivw)
    )

    a <- metrics(ivw, reference)
    b <- metrics(divw, reference)
    c <- metrics(pivw, reference)

    aa <- metrics(ivw[valid], reference)
    bb <- metrics(divw[valid], reference)
    cc <- metrics(pivw[valid], reference)

    results[[k]] <- data.frame(
        epsilon = eps[k],
        sigma_original = s,
        draws = n_draws,
        Huber_IVW_reference = reference,

        IVW_median = a["median"],
        dIVW_median = b["median"],
        pIVW_median = c["median"],

        IVW_RMSE = a["RMSE"],
        dIVW_RMSE = b["RMSE"],
        pIVW_RMSE_valid = c["RMSE"],

        IVW_median_abs_error =
            a["median_abs_error"],
        dIVW_median_abs_error =
            b["median_abs_error"],
        pIVW_median_abs_error_valid =
            c["median_abs_error"],

        dIVW_nonpositive_denominator_rate =
            mean(mu2 <= 0),

        pIVW_negative_variance_rate =
            mean(v2 < 0),

        pIVW_negative_radicand_rate =
            mean(radicand < 0),

        pIVW_invalid_rate =
            mean(!is.finite(pivw)),

        common_valid_rate = mean(valid),

        IVW_common_RMSE = aa["RMSE"],
        dIVW_common_RMSE = bb["RMSE"],
        pIVW_common_RMSE = cc["RMSE"],

        IVW_common_median_abs_error =
            aa["median_abs_error"],
        dIVW_common_median_abs_error =
            bb["median_abs_error"],
        pIVW_common_median_abs_error =
            cc["median_abs_error"],

        package_checks_passed = matched,
        package_version =
            as.character(packageVersion("mr.pivw"))
    )
}

result <- do.call(rbind, results)

write.table(
    result,
    file.path(
        out,
        "Table_real_mr_pIVW_comparison.tsv"
    ),
    sep = "\t",
    quote = FALSE,
    row.names = FALSE
)

png(
    file.path(
        out,
        "Figure_real_mr_pIVW_comparison.png"
    ),
    width = 2400,
    height = 1200,
    res = 300
)

par(mfrow = c(1, 2), mar = c(4, 4.5, 3, 1))

matplot(
    eps,
    cbind(
        result$IVW_common_RMSE,
        result$dIVW_common_RMSE,
        result$pIVW_common_RMSE
    ),
    type = "b",
    log = "xy",
    pch = c(16, 17, 15),
    lty = 1,
    col = c("#3978B9", "#D97706", "#279B87"),
    xlab = "Privacy budget (epsilon)",
    ylab = "RMSE relative to Huber-IVW",
    main = "Common valid draws"
)

legend(
    "topright",
    legend = c("IVW", "dIVW", "pIVW"),
    col = c("#3978B9", "#D97706", "#279B87"),
    pch = c(16, 17, 15),
    lty = 1,
    bty = "n"
)

plot(
    eps,
    100 * result$pIVW_invalid_rate,
    type = "b",
    log = "x",
    ylim = c(0, 100),
    pch = 16,
    col = "#D97706",
    xlab = "Privacy budget (epsilon)",
    ylab = "Invalid estimates (%)",
    main = "pIVW numerical failures"
)

dev.off()

cat("\n=== FINAL ACOT1 pIVW COMPARISON ===\n")

print(
    result[, c(
        "epsilon",
        "IVW_common_RMSE",
        "dIVW_common_RMSE",
        "pIVW_common_RMSE",
        "pIVW_invalid_rate",
        "pIVW_negative_radicand_rate",
        "common_valid_rate",
        "package_checks_passed"
    )],
    digits = 6,
    row.names = FALSE
)

cat("\nHuber-IVW reference:", reference, "\n")
cat("Total privacy draws:", n_draws * length(eps), "\n")
cat("Package cross-checks:", sum(result$package_checks_passed), "\n")
cat("RESULT: PASS\n")
