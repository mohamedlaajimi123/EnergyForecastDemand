---
title: Household Energy Forecasting
sdk: gradio
sdk_version: "5.50.0"
python_version: "3.12"
app_file: app/app.py
---

# Household Energy Forecast Explorer

Choose a test date and supervised models to view a live 24-hour electricity
forecast, uncertainty interval where available, hourly levels, and estimated
sub-meter shares. The app also shows day types, unusual days, and model
comparisons using the included saved artifacts. It does not train models or
download the source dataset at startup.
