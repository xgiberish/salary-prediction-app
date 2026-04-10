import pandas as pd

def clean_salary_data(input_path, output_path):
    df = pd.read_csv(input_path)
    
    columns_to_drop = ["Unnamed: 0", "salary", "salary_currency", "employee_residence"]
    df = df.drop(columns=columns_to_drop, errors="ignore")

    # GROUP JOB TITLES (Reducing noise for the Decision Tree)
    def group_titles(title):
        title = title.lower()
        if 'data scientist' in title: return 'Data Scientist'
        if 'data engineer' in title: return 'Data Engineer'
        if 'analyst' in title: return 'Data Analyst'
        if 'machine learning' in title or 'ml' in title: return 'Machine Learning Engineer'
        if 'manager' in title or 'head' in title or 'director' in title: return 'Management/Lead'
        return 'Other'

    df['job_title'] = df['job_title'].apply(group_titles)
    
    df.to_csv(output_path, index=False)
    print(f"Cleaned data saved to {output_path}")

if __name__ == "__main__":
    clean_salary_data('data/ds_salaries.csv', 'data/cleaned_salaries.csv')