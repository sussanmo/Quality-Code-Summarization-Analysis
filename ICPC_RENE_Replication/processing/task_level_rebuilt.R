args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) stop("Expected the reconstructed cohort and a temporary output directory.")
if (!requireNamespace("lmerTest", quietly = TRUE)) stop("Install lmerTest and lme4.")
suppressPackageStartupMessages(library(lmerTest))
out <- args[[2]]
d <- read.csv(args[[1]], colClasses = c(Participant = "character", Method = "character"))
metrics <- c("FixationCount", "MeanFixationDuration", "TokenSwitches", "CodeSummarySwitches")
if (nrow(d) != 629 || length(unique(d$Participant)) != 27 ||
    length(unique(d$Method)) != 67 || anyDuplicated(d[c("Participant", "Method")]) ||
    sum(d$FixationCount == 0) != 14) stop("Unexpected task cohort.")
if (!all(vapply(d[c("AggregateQuality", metrics)], is.numeric, logical(1))) ||
    any(!is.finite(as.matrix(d[c("AggregateQuality", metrics)])))) stop("Invalid model values.")
for (metric in metrics) {
  if (sd(d[[metric]]) <= 0) stop("Zero predictor SD: ", metric)
  d[[paste0(metric, "_z")]] <- as.numeric(scale(d[[metric]]))
}
d$Participant <- factor(d$Participant)
d$Method <- factor(d$Method)
null_formula <- AggregateQuality ~ 1 + (1 | Participant) + (1 | Method)
full_formula <- AggregateQuality ~ FixationCount_z + MeanFixationDuration_z +
  TokenSwitches_z + CodeSummarySwitches_z + (1 | Participant) + (1 | Method)
null <- lmer(null_formula, data = d, REML = TRUE, na.action = na.fail)
full <- lmer(full_formula, data = d, REML = TRUE, na.action = na.fail)
null_ml <- update(null, REML = FALSE)
full_ml <- update(full, REML = FALSE)
for (fit in list(null, full, null_ml, full_ml)) {
  if (nobs(fit) != 629 || fit@optinfo$conv$opt != 0 ||
      length(fit@optinfo$warnings) || length(fit@optinfo$conv$lme4$messages) ||
      length(lme4::fixef(fit, add.dropped = TRUE)) != length(lme4::fixef(fit)))
    stop("Model failed sample, convergence, or rank checks.")
}
variance <- do.call(rbind, lapply(list(Null = null, Full = full), function(fit) {
  p <- as.numeric(VarCorr(fit)$Participant[1]); m <- as.numeric(VarCorr(fit)$Method[1])
  e <- sigma(fit)^2; fixed <- var(as.vector(model.matrix(fit) %*% fixef(fit)))
  total <- p + m + e
  data.frame(ParticipantVariance = p, MethodVariance = m, ResidualVariance = e,
             ParticipantICC = p / total, MethodICC = m / total,
             MarginalR2 = fixed / (fixed + total), ConditionalR2 = (fixed + p + m) / (fixed + total),
             Converged = TRUE, Singular = lme4::isSingular(fit))
}))
variance <- data.frame(Model = rownames(variance), variance, row.names = NULL)
coef_table <- function(fit) {
  x <- as.data.frame(coef(summary(fit))); x$Predictor <- rownames(x)
  names(x) <- c("Estimate", "SE", "DF", "t", "p", "Predictor")
  x$CI_Lower <- x$Estimate - qt(.975, x$DF) * x$SE
  x$CI_Upper <- x$Estimate + qt(.975, x$DF) * x$SE
  x[, c("Predictor", "Estimate", "SE", "DF", "t", "p", "CI_Lower", "CI_Upper")]
}
coefficients <- coef_table(full)
coefficients$BH_p <- NA_real_
coefficients$BH_p[-1] <- p.adjust(coefficients$p[-1], "BH")
coefficients$PartialR2_t_approx <- NA_real_
coefficients$PartialR2_t_approx[-1] <- coefficients$t[-1]^2 / (coefficients$t[-1]^2 + coefficients$DF[-1])
comparison <- anova(null_ml, full_ml)
tests <- data.frame(NullN = nobs(null_ml), FullN = nobs(full_ml),
  NullAIC = AIC(null_ml), FullAIC = AIC(full_ml),
  NullLogLik = as.numeric(logLik(null_ml)), FullLogLik = as.numeric(logLik(full_ml)),
  Chisq = comparison$Chisq[2], DF = comparison$Df[2], p = comparison$`Pr(>Chisq)`[2],
  DeltaMarginalR2 = variance$MarginalR2[2] - variance$MarginalR2[1])
write.csv(coef_table(null), file.path(out, "null_intercept.csv"), row.names = FALSE)
write.csv(coefficients, file.path(out, "joint_fixed_effects.csv"), row.names = FALSE)
write.csv(variance, file.path(out, "variance_icc_r2.csv"), row.names = FALSE)
write.csv(tests, file.path(out, "ml_model_comparison.csv"), row.names = FALSE)
descriptives <- do.call(rbind, lapply(c("AggregateQuality", metrics), function(x) {
  data.frame(Measure = x, N = length(d[[x]]), Mean = mean(d[[x]]), SD = sd(d[[x]]),
             Median = median(d[[x]]), Min = min(d[[x]]), Max = max(d[[x]]))
}))
write.csv(descriptives, file.path(out, "task_descriptives.csv"), row.names = FALSE)
res <- residuals(full) / sigma(full)
png(file.path(out, "residual_vs_fitted.png"), width = 1400, height = 1100, res = 170)
plot(fitted(full), res, pch = 16, cex = .5, col = adjustcolor("black", .45),
     xlab = "Conditional fitted value", ylab = "Conditional residual / residual SD")
abline(h = 0, col = "red"); dev.off()
png(file.path(out, "residual_qq.png"), width = 1400, height = 1100, res = 170)
qqnorm(res, main = "Conditional residual Q-Q"); qqline(res, col = "red"); dev.off()
png(file.path(out, "random_effect_qq.png"), width = 1800, height = 900, res = 160)
par(mfrow = c(1, 2))
for (group in c("Participant", "Method")) {
  v <- ranef(full)[[group]][, 1]
  qqnorm(v, main = paste(group, "conditional modes")); qqline(v, col = "red")
}
dev.off()
influence_fit <- lme4::lmer(full_formula, data = d, REML = TRUE, na.action = na.fail)
infl <- influence(influence_fit, groups = "Participant", maxfun = 10000)
cook <- cooks.distance(infl)
if (any(!is.finite(cook))) stop("Non-finite participant influence values.")
influence_table <- data.frame(Participant = as.character(infl$deleted),
                              CooksDistance = as.numeric(cook),
                              Converged = as.logical(infl$converged))
if (any(!influence_table$Converged)) warning("Some influence refits did not converge; inspect the influence table.")
write.csv(influence_table, file.path(out, "participant_influence.csv"), row.names = FALSE)
png(file.path(out, "participant_influence.png"), width = 1800, height = 1000, res = 170)
barplot(influence_table$CooksDistance, names.arg = influence_table$Participant, las = 2,
        ylab = "Cook's distance", main = "Leave-one-participant-out influence")
dev.off()
cat("R:", R.version.string, " lme4:", as.character(packageVersion("lme4")),
    " lmerTest:", as.character(packageVersion("lmerTest")), "\n")
