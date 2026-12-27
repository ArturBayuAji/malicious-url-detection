# Application Testing Results

**Project:** Malicious URL Detection
**Milestone:** Model Selection & Application Integration
**Test date:** 2026-12-27

## 1. Automated tests

The complete automated test suite was executed after application integration.

| Test scope | Result |
|---|---:|
| Predictor-specific tests | 19 passed (4.24 seconds was the full-suite run; predictor-only run was previously 1.68 seconds) |
| Complete test suite | 85 passed in 4.24 seconds |

No automated test failures were reported.

## 2. Manual end-to-end tests

The following cases were entered through the Streamlit interface running locally.

| ID | Test input / scenario | Expected behavior | Observed result | Status |
|---|---|---|---|---|
| APP-01 | Benign sample: `linkedin.com/pub/mark-poznansky/2a/b64/71b` | Predict Benign | Benign; malicious probability 10.05%; threshold 0.55 | PASS |
| APP-02 | Malware sample: `https://spdtextile.com/sport/499Cl2.exe` | Predict Malicious | Malicious; malicious probability 99.86%; threshold 0.55 | PASS |
| APP-03 | Empty input | Show input validation message; do not crash | `URL must not be empty or whitespace-only.` | PASS |
| APP-04 | Whitespace-only input | Show input validation message; do not crash | `URL must not be empty or whitespace-only.` | PASS |
| APP-05 | Invalid port: `https://example.com:99999/test` | Handle the URL without crashing and complete inference | Malicious; malicious probability 98.69%; threshold 0.55 | PASS |
| APP-06 | Malformed authority: `https://[invalid-host/test` | Handle parsing error without crashing; expose feature values | Malicious; malicious probability 96.41%; `parse_error=1`, `invalid_port=0` | PASS |

For APP-05 and APP-06, PASS means the application handled the input and completed the intended processing path. The model's predicted class is not ground truth for these malformed inputs.

## 3. Interpretation and limitations

- The manual tests confirm that the Streamlit interface, URL feature extraction, model loading, inference, threshold decision, and feature display operate together for the tested cases.
- The two labeled URL examples (APP-01 and APP-02) were sampled from the stratified test partition that had already been used in the final model evaluation. They are application smoke tests, not a new independent evaluation set.
- The two sample predictions matching their dataset labels must not be interpreted as 100% model accuracy or evidence of production readiness.
- A Malicious prediction for malformed input is a model output, not proof that the input points to a real malicious website.
- A Benign prediction is not a guarantee that a URL is safe. The model uses 17 structural URL features and does not inspect domain reputation, DNS, page content, certificates, or site behavior.

## 4. Conclusion

All 85 automated tests passed after application integration. All six manual application test cases completed with the expected application behavior. The application integration milestone is functionally validated for these tested scenarios, subject to the model and dataset limitations described above.
