 AI Ticket Assistant: ML Baseline and Data Quality Analysis

## Project Overview

This project explores whether customer support tickets can be automatically classified by ticket type and ticket priority using machine learning.

The system uses customer support ticket text fields to create a combined text feature, then applies TF-IDF vectorization and a Linear Support Vector Classifier to predict:

- Ticket Type
- Ticket Priority

After testing the models, the results showed limited predictive performance. This suggested that the dataset may not contain enough strong signal in the available text fields to reliably classify ticket categories or priority levels.

Because of this, the project was expanded from a simple classification model into a data quality and AI readiness analysis.

## Business Problem

Customer support teams often need to route tickets quickly based on issue type and urgency. Manual ticket triage can be time-consuming, inconsistent, and difficult to scale.

An AI ticket assistant could help support teams by:

- Automatically identifying the type of customer issue
- Estimating ticket priority
- Supporting faster ticket routing
- Reducing manual triage effort
- Highlighting where data quality limits automation

## Dataset

The dataset includes customer support ticket information such as:

- Ticket Subject
- Ticket Description
- Product Purchased
- Ticket Channel
- Ticket Type
- Ticket Priority

A new feature called `Combined_Text` was created by combining multiple text-based fields into one input column for machine learning.

## Methodology

The project followed these steps:

1. Loaded and inspected the customer support ticket dataset
2. Created a combined text feature from ticket-related fields
3. Saved a cleaned version of the dataset
4. Split the data into training and testing sets
5. Converted text into numerical features using TF-IDF
6. Trained LinearSVC classification models
7. Evaluated performance using precision, recall, F1-score, and accuracy

## Models Used

Two separate models were built:

### Ticket Type Model

Predicts the category of the support ticket.

Example categories may include:

- Billing inquiry
- Technical issue
- Refund request
- Product inquiry
- Cancellation request

### Ticket Priority Model

Predicts the urgency level of the ticket.

Example priority levels may include:

- Low
- Medium
- High
- Critical

## Key Finding

The ticket type model achieved limited accuracy, even after using TF-IDF and LinearSVC. This suggested that the issue was not simply the algorithm, but the quality and usefulness of the dataset itself.

Many ticket records appeared to have overlapping language, generic descriptions, or weak separation between labels. As a result, the model had difficulty learning reliable patterns.

## Data Quality Insight

This project demonstrates an important machine learning lesson:

A model can only perform well if the dataset contains meaningful patterns that connect the input features to the target labels.

In this case, low model performance highlighted possible data quality issues such as:

- Generic ticket text
- Overlapping ticket categories
- Weak relationship between text fields and labels
- Insufficient label clarity
- Limited signal for predicting priority

## Tools and Technologies

- Python
- pandas
- scikit-learn
- TF-IDF Vectorization
- LinearSVC
- Classification Metrics

## Project Files

```text
AI-Ticket-Assistant/
│
├── cleaned_tickets.csv
├── ticket_model_type.py
├── priority_ticket_model.py
├── requirements.txt
└── README.md