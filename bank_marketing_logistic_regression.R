# =============================================================================
# Predicting Term Deposit Subscriptions in Retail Banking
# Hierarchical Logistic Regression Analysis
#
# Author: Jai Tajvir Baloda
# Module: Statistics for Business, MSc Business Analytics
# Dataset: termsv.xlsx (40,964 customer interactions from a direct marketing campaign)
#
# Summary: Builds a binary classification model through a four-stage
# hierarchical process to predict which customers will subscribe to a term
# deposit, using behavioural, social, financial, and macroeconomic predictors.
# Includes odds-ratio interpretation and full diagnostics (VIF, Cook's
# Distance, residual analysis, confusion matrix).
#
# Note: Place termsv.xlsx in the same folder as this script, or set your own
# working directory below before running.
# =============================================================================

# Install/Load libraries

# install.packages("ggplot2")
# install.packages("readxl")
# install.packages("scales")
# install.packages("psych")
# install.packages("caret")
# install.packages("carData")
# install.packages("lmtest")
# install.packages("stargazer")

library(ggplot2)
library(dplyr)
library(readxl)
library(scales)
library(psych)
library(caret)
library(car)
library(lmtest)
library(stargazer)
options(scipen = 999)

# Setting working directory and reading the data

# setwd("your/working/directory/here")  # <- set your own path, or keep the data file alongside this script
getwd()
data <- read_excel("termsv.xlsx")

# STAGE 1: Exploration & Data Cleaning

# Exploring the data

glimpse(data)
str(data)
summary(data)

# Found 2 missing values in age column. Decided to remove them

sum(is.na(data$age))
data <- data[!is.na(data$age), ]

# Verifying changes

summary(data)

# Checking categorical variable counts

data %>% count(gender)
data %>% count(occupation)
data %>% count(salary_level)
data %>% count(marital_status)
data %>% count(education_level)
data %>% count(credit_default)
data %>% count(has_mortgage)
data %>% count(has_personal_loan)
data %>% count(has_car_insurance)
data %>% count(has_life_insurance)
data %>% count(has_savings_account)
data %>% count(has_current_account)
data %>% count(has_credit_card)
data %>% count(contact_method)
data %>% count(month)
data %>% count(day)
data %>% count(prev_campaign_outcome)

# Additional values were observed in multiple categorical variables, including
# salary_level, marital_status, month, and day. Decided to rearrange them.

data$salary_level <- replace(data$salary_level, data$salary_level == "med", "medium")
data$marital_status <- replace(data$marital_status, is.na(data$marital_status),"unknown")
data$month <- replace(data$month, data$month == "july", "jul")
data$day <- replace(data$day, data$day == "friday", "fri")

# Verifying changes

data %>% count(salary_level)
data %>% count(marital_status)
data %>% count(month)
data %>% count(day)

# Character variables were converted to factor variables to ensure correct
# categorical representation for analysis and modeling.

data <- data %>% mutate_if(is.character, as.factor)

# Verifying changes

summary(data)
str(data)

# Describing the data and checking for outliers for my hypothesis variables

describe(data$age)
summary(data$age)
plot(data$age)
boxplot(data$age)
hist(data$age)

describe(data$salary_level)
summary(data$salary_level)
plot(data$salary_level)

describe(data$prev_campaign_outcome)
summary(data$prev_campaign_outcome)
plot(data$prev_campaign_outcome)

describe(data$number_contacts)
summary(data$number_contacts)
plot(data$number_contacts)
boxplot(data$number_contacts)
hist(data$number_contacts)

describe(data$contact_duration)
summary(data$contact_duration)
plot(data$contact_duration)
boxplot(data$contact_duration)
hist(data$contact_duration)


# STAGE 2: Visualizations (Hypothesis Testing)

# Bivariate Visualizations

# 1. Age vs Subscribed (Boxplot)
# Logic: Tests H1; explores if older populations, who often seek stable investments, 
# are more likely to subscribe
ggplot(data, aes(x = subscribed, y = age, fill = subscribed)) +
  geom_boxplot(alpha = 0.7) +
  scale_fill_manual(values = c("no" = "grey", "yes" = "black")) +
  labs(title = "Relationship Between Age and Subscription",
       x = "Subscribed (Yes/No)", y = "Age (Years)") + # Clear units
  theme_minimal()

# 2. Contact Duration vs Subscribed (Boxplot)
# Logic: Tests H2; duration is a proxy for customer engagement
ggplot(data, aes(x = subscribed, y = contact_duration, fill = subscribed)) +
  geom_boxplot(alpha = 0.7) +
  coord_cartesian(ylim = c(0, 1500)) + 
  scale_fill_manual(values = c("no" = "pink", "yes" = "lightblue")) +
  labs(title = "Contact Duration vs Subscription Status",
       x = "Subscribed", y = "Duration (Seconds)") + # Clear units
  theme_minimal()

# 3. Number of Contacts vs Subscribed (Bar Chart)
# Logic: Tests H3; subsetting to <= 10 contacts highlights 'marketing fatigue' 
# and the point where outreach reaches diminishing returns
ggplot(subset(data, number_contacts <= 10), aes(x = as.factor(number_contacts), fill = subscribed)) +
  geom_bar(position = "fill") +
  scale_y_continuous(labels = scales::percent) +
  scale_fill_manual(values = c("no" = "grey", "yes" = "black")) +
  labs(title = "Subscription Likelihood by Number of Contacts",
       x = "Number of Contacts (Count)", y = "Subscription Percentage (%)") +
  theme_minimal()

# 4. Salary Level vs Subscribed (Stacked Bar)
# Logic: Tests H4; determines if higher disposable income tiers correlate with 
# a higher propensity for term deposits
ggplot(data, aes(x = salary_level, fill = subscribed)) +
  geom_bar(position = "fill") +
  scale_y_continuous(labels = scales::percent) +
  scale_fill_manual(values = c("no" = "lightblue", "yes" = "red")) +
  labs(title = "Subscription Proportion by Salary Tier",
       x = "Salary Level (Low to High)", y = "Subscription Percentage (%)") +
  theme_minimal()

# 5. Previous Outcome vs Subscribed (Stacked Bar)
# Logic: Tests H5; visually proves the 'habit effect' where past success strongly 
# predicts current subscription probability
ggplot(data, aes(x = prev_campaign_outcome, fill = subscribed)) +
  geom_bar(position = "fill") +
  scale_y_continuous(labels = scales::percent) +
  scale_fill_manual(values = c("no" = "grey", "yes" = "black")) +
  labs(title = "Effect of Previous Campaign Success on Subscription",
       x = "Previous Outcome", y = "Subscription Percentage (%)") +
  theme_minimal()


# The Multivariate Visualizations

# 1. Age, Salary, and Subscription (Faceted Density)

data$salary_level <- factor(data$salary_level, 
                            levels = c("low", "medium", "high"))

# Logic: Investigates if the demographic age profile of subscribers shifts 
# significantly across different wealth (salary) tiers
ggplot(data, aes(x = age, fill = subscribed)) +
  geom_density(alpha = 0.6) +
  facet_wrap(~salary_level) +
  scale_fill_manual(values = c("no" = "grey", "yes" = "gold")) +
  labs(title = "Age Distribution by Subscription across Salary Tiers",
       x = "Age (Years)", y = "Density", fill = "Subscribed?") +
  theme_minimal()

# 2. Duration, Previous Outcome, and Subscription (Faceted Jitter)
# Logic: Tests if talk time remains the primary driver of success regardless 
# of the customer's prior history with the bank
ggplot(data, aes(x = subscribed, y = contact_duration, color = subscribed)) +
  geom_jitter(alpha = 0.3) +
  facet_wrap(~prev_campaign_outcome) +
  scale_color_manual(values = c("no" = "grey", "yes" = "darkblue")) +
  labs(title = "Interaction of Talk Time and Past Success on Current Outcome",
       x = "Subscribed", y = "Duration (Seconds)") +
  theme_minimal()

# 3. Contact Duration, Salary Levels, and Subscription
# Logic: Compares median talk time across salary levels to see if higher-income 
# earners require more persuasion (duration) to commit capital

ggplot(data, aes(x = subscribed, y = contact_duration, fill = subscribed)) +
  geom_boxplot(alpha = 0.7, outlier.shape = NA) + 
  facet_wrap(~salary_level) +
  scale_fill_manual(values = c("no" = "grey", "yes" = "black")) + 
  coord_cartesian(ylim = c(0, 1200)) + 
  labs(title = "Interest vs. Wealth: How Talk Time Influences Subscription",
       subtitle = "Comparing talk time (seconds) across different salary tiers",
       x = "Subscribed (Yes/No)", 
       y = "Contact Duration (Units: Seconds)",
       fill = "Subscribed?") +
  theme_minimal() +
  theme(legend.position = "bottom",
        strip.text = element_text(face = "bold")) 

# 4. Age, Contact Method, and Subscription (Violin Plot)
# Logic: Investigates if older subscribers prefer traditional telephones vs. 
# cellular methods, helping target demographic groups by method
ggplot(data, aes(x = contact_method, y = age, fill = subscribed)) +
  geom_violin(alpha = 0.7) +
  scale_fill_manual(values = c("no" = "grey", "yes" = "black")) +
  labs(title = "Age Distribution and Contact Method for Subscribers",
       x = "Contact Method", y = "Age (Years)") +
  theme_minimal()

# 5. Salary Level, Education, and Subscription (Heatmap-style)
# Logic: Summarizes success rates to identify 'hot spots' (e.g., high salary + 
# highly educated) for high-conversion marketing segments 
data_summary <- data %>%
  group_by(salary_level, education_level) %>%
  summarize(success_rate = mean(subscribed == "yes"))

ggplot(data_summary, aes(x = salary_level, y = education_level, fill = success_rate)) +
  geom_tile(color = "white") +
  scale_fill_gradient(low = "grey", high = "black", labels = scales::percent) +
  labs(title = "Subscription Success Rate by Education and Salary",
       x = "Salary Level", y = "Education Level", fill = "Success Rate") +
  theme_minimal()



# STAGE 3: Measures of Association 

# H1: Age (Continuous) vs Subscribed (Categorical)
# Using T-test to compare mean age between 'yes' and 'no' groups 
t.test(age ~ subscribed, data = data)

# H2: Contact Duration (Continuous) vs Subscribed (Categorical)
# Using T-test to check if longer talk time leads to more subscriptions 
t.test(contact_duration ~ subscribed, data = data)

# H3: Number of Contacts (Continuous) vs Subscribed (Categorical)
# Using T-test to check for the effect of marketing fatigue 
t.test(number_contacts ~ subscribed, data = data)

# H4: Salary Level (Categorical) vs Subscribed (Categorical)
# Using Chi-Square test for two categorical variables
chisq.test(data$salary_level, data$subscribed)

# H5: Previous Campaign Outcome (Categorical) vs Subscribed (Categorical)
# Using Chi-Square test to see if past success predicts future success
chisq.test(data$prev_campaign_outcome, data$subscribed)
           
           
# Stage 4: Logistic Regression

# Setting a seed so the results stay the same every time
set.seed(40485958)

# Splitting 80% for training and 20% for testing
index <- createDataPartition(data$subscribed, p=0.8, list=FALSE)
train_data <- data[index, ]
test_data <- data[-index, ]

# Building Model 1

# I start with my core 5 hypotheses (Age, Duration, Contacts, Salary, and Outcome).
# I used family = "binomial" because my target 'subscribed' is a binary yes/no.

model1 <- glm(subscribed ~ age + contact_duration + number_contacts + 
                salary_level + prev_campaign_outcome, 
              data = train_data, family = "binomial")

#Reviewing initial significance and baseline AIC

summary(model1)

# Adding marital status, education, and occupation to see if personal 
# circumstances provide more insight than just behavioral data

formula2 <- subscribed ~ age + contact_duration + number_contacts + 
  salary_level + prev_campaign_outcome + 
  marital_status + education_level + occupation
model2 <- glm(formula2, data = train_data, family = "binomial")

summary(model2)
  
# Now adding existing loans (mortgage and personal) to see if current debt 
# influences the decision to take on a new term deposit.

formula3 <- subscribed ~ age + contact_duration + number_contacts + 
  salary_level + prev_campaign_outcome + 
  marital_status + education_level + occupation +
  has_mortgage + has_personal_loan
model3 <- glm(formula3, data = train_data, family = "binomial")

summary(model3)

# Finally, I added wider economic indicators (employment rate and consumer confidence)
# to see how the external market environment impacts bank marketing success.

formula4 <- subscribed ~ age + contact_duration + number_contacts + 
  salary_level + prev_campaign_outcome + 
  marital_status + education_level + occupation +
  has_mortgage + has_personal_loan +
  empl_var_rate + cons_conf_index
model4 <- glm(formula4, data = train_data, family = "binomial")

summary(model4)




# Calculate Odds Ratios for the final model
exp(model4$coefficients)

# I am also calculating 95% Confidence Intervals. If the interval crosses 1, 
# I know the variable is not a statistically significant predictor
exp(confint(model4))


# 1. Multicollinearity check

# I need to ensure my variables aren't too highly correlated. I created a version 
# without 'has_personal_loan' because it was causing a "singularity" (perfect 
# correlation) with mortgage status. I am checking the VIF; values under 10 
# confirm my model is stable.
formula4_vif <- subscribed ~ age + contact_duration + number_contacts + 
  salary_level + prev_campaign_outcome + 
  marital_status + education_level + occupation +
  has_mortgage + empl_var_rate + cons_conf_index

model4_vif <- glm(formula4_vif, data = train_data, family = "binomial")

vif(model4_vif)


# 2. Influential cases (Cook's Distance)

# I am checking for outliers that 
# might be unfairly tilting my model. I'm looking for any case with a Cook's 
# Distance > 1. Finding 0 cases confirms my results are robust.
train_data$cook <- cooks.distance(model4)
sum(train_data$cook > 1)

# Visualizing Cook's Distance with a red threshold line at 1.0. 
# Strategic use of color here helps highlight any potential problem areas.

plot(
  train_data$cook,
  type = "h",
  main = "Cook's Distance for Influential Observations",
  ylab = "Cook's Distance",
  xlab = "Observation Index"
)
abline(h = 1, col = "red", lty = 2)



# 1. Predict probabilities for the test data

# This is the final step for Model 4. I am calculating predicted probabilities 
# and then classifying them into "yes" or "no" using the standard 0.5 threshold.

predictions_prob <- predict(model4, newdata = test_data, type = "response")

# 2. Convert probabilities to "yes" / "no" using the 0.5 threshold 
# Ensure the labels match your data's factor levels (lowercase 'yes'/'no')
class_pred <- as.factor(ifelse(predictions_prob > 0.5, "yes", "no"))

# 3. Use Caret to produce the Confusion Matrix and Accuracy Statistics 
postResample(class_pred, test_data$subscribed)
confusionMatrix(data = class_pred, reference = test_data$subscribed)

# Since Logistic Regression doesn't have a standard R-squared, I am using a
# function to calculate Nagelkerke R2. This tells me what 
# percentage of the variation in subscriptions my model explains.

logisticPseudoR2s <- function(LogModel) {
  dev <- LogModel$deviance
  nullDev <- LogModel$null.deviance
  modelN <- length(LogModel$fitted.values)
  R.l <-  1 -  dev / nullDev
  R.cs <- 1- exp ( -(nullDev - dev) / modelN)
  R.n <- R.cs / ( 1 - ( exp (-(nullDev / modelN))))
  cat("Pseudo R^2 for logistic regression\n")
  cat("Hosmer and Lemeshow R^2  ", round(R.l, 3), "\n")
  cat("Cox and Snell R^2        ", round(R.cs, 3), "\n")
  cat("Nagelkerke R^2           ", round(R.n, 3),    "\n")
}

# Running the R-squared check on all models to prove the 12-variable final 
# model (Model 4) is the most powerful.

logisticPseudoR2s(model1)

logisticPseudoR2s(model2)

logisticPseudoR2s(model3)

logisticPseudoR2s(model4)

# Reporting all model data throught stargazer

output_file <- "Model_Comparison.html"

# Generate the stargazer table and save to file
stargazer(model1, model2, model3, model4, 
          type = "html",                       # 'html' format is best for Word/Excel
          out = output_file,                   # This line saves the file to your computer
          title = "Table 3: Hierarchical Logistic Regression Model Comparison",
          dep.var.labels = "Subscription Success (Yes)",
          column.labels = c("Baseline", "Social", "Financial", "Final"),
          
          # Converting log-odds to Odds Ratios for easier business interpretation
          apply.coef = exp, 
          p.auto = TRUE, 
          
          # Statistics and Fit Measures
          keep.stat = c("n", "aic"), 
          add.lines = list(c("Nagelkerke R2", "0.377", "0.401", "0.401", "0.477")),
          
          # Visual formatting and Stars
          star.cutoffs = c(0.05, 0.01, 0.001),
          notes = "Coefficients are reported as Odds Ratios. *p<0.05; **p<0.01; ***p<0.001",
          notes.append = FALSE,
          single.row = TRUE)


