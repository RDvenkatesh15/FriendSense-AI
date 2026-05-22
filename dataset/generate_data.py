import pandas as pd
import numpy as np
import os

def generate_friendship_data(num_samples=5000):
    np.random.seed(42)
    
    # We want balanced classes
    categories = ['Close Friend', 'Good Friend', 'Casual Friend', 'Distant Friend']
    samples_per_class = num_samples // len(categories)
    
    data = []
    
    for category in categories:
        for _ in range(samples_per_class):
            if category == 'Close Friend':
                messages_per_day = int(np.random.normal(50, 20))
                response_time_minutes = int(np.random.normal(5, 5))
                calls_per_week = int(np.random.normal(5, 2))
                meetups_per_month = int(np.random.normal(8, 3))
                emotional_support_score = int(np.random.normal(9, 1))
                trust_score = int(np.random.normal(9, 1))
                years_of_friendship = round(np.random.normal(8, 4), 1)
                social_media_interaction = int(np.random.normal(8, 2))
            elif category == 'Good Friend':
                messages_per_day = int(np.random.normal(20, 10))
                response_time_minutes = int(np.random.normal(30, 20))
                calls_per_week = int(np.random.normal(2, 1))
                meetups_per_month = int(np.random.normal(3, 2))
                emotional_support_score = int(np.random.normal(7, 1.5))
                trust_score = int(np.random.normal(7, 1.5))
                years_of_friendship = round(np.random.normal(5, 3), 1)
                social_media_interaction = int(np.random.normal(5, 2))
            elif category == 'Casual Friend':
                messages_per_day = int(np.random.normal(5, 5))
                response_time_minutes = int(np.random.normal(120, 60))
                calls_per_week = int(np.random.normal(0.5, 0.5))
                meetups_per_month = int(np.random.normal(1, 1))
                emotional_support_score = int(np.random.normal(4, 1.5))
                trust_score = int(np.random.normal(5, 1.5))
                years_of_friendship = round(np.random.normal(3, 2), 1)
                social_media_interaction = int(np.random.normal(3, 2))
            else: # Distant Friend
                messages_per_day = int(np.random.normal(1, 2))
                response_time_minutes = int(np.random.normal(1440, 720)) # Days
                calls_per_week = 0
                meetups_per_month = int(np.random.normal(0.2, 0.5))
                emotional_support_score = int(np.random.normal(2, 1))
                trust_score = int(np.random.normal(3, 1.5))
                years_of_friendship = round(np.random.normal(5, 4), 1)
                social_media_interaction = int(np.random.normal(1, 1))
                
            # Clip values to realistic ranges
            messages_per_day = max(0, min(300, messages_per_day))
            response_time_minutes = max(1, min(10080, response_time_minutes)) # up to a week
            calls_per_week = max(0, min(50, calls_per_week))
            meetups_per_month = max(0, min(30, meetups_per_month))
            emotional_support_score = max(1, min(10, emotional_support_score))
            trust_score = max(1, min(10, trust_score))
            years_of_friendship = max(0.1, min(50.0, years_of_friendship))
            social_media_interaction = max(0, min(10, social_media_interaction))
            
            data.append([
                messages_per_day,
                response_time_minutes,
                calls_per_week,
                meetups_per_month,
                emotional_support_score,
                trust_score,
                years_of_friendship,
                social_media_interaction,
                category
            ])
            
    df = pd.DataFrame(data, columns=[
        'Messages_Per_Day',
        'Response_Time_Minutes',
        'Calls_Per_Week',
        'Meetups_Per_Month',
        'Emotional_Support_Score',
        'Trust_Score',
        'Years_of_Friendship',
        'Social_Media_Interaction',
        'Friendship_Category'
    ])
    
    # Shuffle the dataset
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df

if __name__ == '__main__':
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(script_dir, 'friendship_data_5000.csv')
    
    print(f"Generating balanced synthetic data with 5000 records...")
    df = generate_friendship_data(5000)
    df.to_csv(output_path, index=False)
    print(f"Data saved to {output_path}")
    print(df.head())
    print(df['Friendship_Category'].value_counts())
