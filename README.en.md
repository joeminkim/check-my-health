[한국어](README.md) | **English**

# Get a sense of your health before your checkup

This app shows, as a percentage, how likely it is that a test you haven't taken yet would come back outside the reference range.

**→ https://check-my-health.vercel.app** (the app is in Korean only)

> This is not a diagnosis. Use it only as a reference when deciding whether to get tested.

## Two ways to use it

| | What you enter | What it tells you about |
|---|---|---|
| **Questionnaire** | Things you already know, such as age, height and weight, family history, and lifestyle habits | Blood glucose · blood lipids · uric acid |
| **Checkup report** | The values on your report, typed in or read from a photo | Tests missing from your report: HbA1c · uric acid · urine albumin-to-creatinine ratio |

To use a checkup report, you need **blood test, blood pressure, height, weight, waist circumference, and urine protein** values, all measured on the same day.
You can add up to 4 photos at a time. You check and correct the values read from them before anything is calculated.

You can't use the app if you are pregnant or under 19. Some results are not shown if you have already been diagnosed
or if the model doesn't work well for your case.

## How it was built

The models were trained on data from adults aged 19 and over who took part in the 9th Korea National Health and Nutrition Examination Survey (KNHANES). Each test has its own model.

| Method | What it predicts | People in training data | Data |
|---|---|---:|---|
| Questionnaire | Fasting glucose of 110 mg/dL or higher, or HbA1c of 6.1% or higher | 9,124 | 2022–2023 |
| Questionnaire | At least one of total cholesterol, LDL, HDL, or triglycerides outside the reference range | 6,982 | 2022–2023 |
| Questionnaire | Uric acid of 7.0 mg/dL or higher | 10,640 | 2022–2023 |
| Checkup report | HbA1c of 6.1% or higher (in people with no diabetes diagnosis and fasting glucose below 110 mg/dL) | 9,686 | 2022–2023, part of 2024 |
| Checkup report | Uric acid of 7.0 mg/dL or higher | 12,750 | 2022–2023, part of 2024 |
| Checkup report | Urine albumin-to-creatinine ratio of 30 mg/g or higher | 12,339 | 2022–2023, part of 2024 |

**The final evaluation has not been done yet.** Half of the 2024 data has been kept out of training and performance comparisons so it can be used for that evaluation.
Photo reading has only been tested on made-up reports. Its accuracy on real reports has not been checked.

## What happens to the information you enter

- **Questionnaire:** Your answers, the calculated results, records of how you used the screens, and any feedback you send are stored. Your IP address, location (city, postal code, coordinates),
  and information that identifies your browser and device are stored with them.
- **Values typed in from a checkup report:** Not stored.
- **Photos of a checkup report:** This app does not store them, but it **sends them to Google Gemini** to read the numbers. They are sent only if you agree.
  Please cover your name and registration number first. We have not yet been able to confirm how long Google keeps the photos.
  If that worries you, type the values in instead.

## Folder structure

```
├── api/        Deployed server
├── public/     Screens: index.html (questionnaire), photo.html (checkup report)
├── prep/       Data preparation, input conversion, models, photo reading
├── models/     Trained, saved models
├── eda/        Analysis notebooks and scripts
├── checks/     Verification scripts, run before reporting any number
├── docs/       Data notes, design and evaluation records
└── html/       One-page summaries made for review
```

Each file is described in [index.md](index.md) (in Korean).
The raw survey data is not in this repository because it cannot be redistributed.

## Source

Korea National Health and Nutrition Examination Survey (KNHANES), 2022–2024. Korea Disease Control and Prevention Agency (KDCA).
