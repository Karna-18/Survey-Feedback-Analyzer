import csv                          
import re                           

def Check_theme(feedback):
    feedback = feedback.lower()
    words = set(re.findall(r'\b\w+\b', feedback))
    themes = {
        "support": ["support", "refund", "help"],
        "delivery": ["delivery", "delayed", "packaging", "damaged"],
        "pricing": ["price", "expensive", "value"],
        "app": ["crash", "search", "app", "checkout"],
            }
    for theme, keywords in themes.items():
        for keyword in keywords:
            if keyword in words:
                return(theme)
            
                
    return("other")

def sentiment_analysis(rating):
    try:
        rating = int(rating)
        if rating >= 4:
            return "Positive"
        elif rating == 3:
            return "Neutral"
        else:
            return "Negative"
    except ValueError:
        return "Invalid rating"

with open('data/test_set.csv', 'r', encoding="utf-8-sig") as file:
    csv_reader = csv.DictReader(file)
    # header = next(csv_reader)  # Skip the header row
    total_responses = 0
    correct = 0
    theme_predictions = 0
    sentiment_predictions = 0
    for row in csv_reader:
        total_responses += 1
        respondent_id = int(row['respondent_id'])
        truth_theme = (row['truth_theme']).lower()
        truth_sentiment = (row['truth_sentiment']).lower()
        feedback = row['feedback']
        theme = Check_theme(feedback)
        sentiment = sentiment_analysis(row['rating'])
        if theme.lower() == truth_theme and sentiment.lower() == truth_sentiment:
            correct += 1
        if theme.lower() == truth_theme:
            theme_predictions += 1
        if sentiment.lower() == truth_sentiment:
            sentiment_predictions += 1
        if theme.lower() != truth_theme or sentiment.lower() != truth_sentiment:
            print("Below is the incorrect prediction:")
            print(f"Respondent ID: {respondent_id}, Feedback: {feedback}, Predicted Theme: {theme}, Predicted Sentiment: {sentiment}, Truth Theme: {truth_theme}, Truth Sentiment: {truth_sentiment}")

print(f"Total responses: {total_responses}")
print(f"Correct predictions: {correct}")
print(f"Theme predictions: {theme_predictions}")
print(f"Sentiment predictions: {sentiment_predictions}")
print(f"Accuracy: {correct/total_responses*100:.2f}%")