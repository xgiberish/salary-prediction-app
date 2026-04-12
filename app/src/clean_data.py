import pandas as pd
import os
import logging

logger = logging.getLogger("app")

def clean_salary_data(input_path, output_path):
    try:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        logger.info(f"Loading raw data from {input_path}")
        df = pd.read_csv(input_path)

        # Cleaning logic
        columns_to_drop = ["Unnamed: 0", "salary", "salary_currency", "employee_residence"]
        df = df.drop(columns=columns_to_drop, errors="ignore")

        country_map = {
            'US': 'United States', 'GB': 'United Kingdom', 'CA': 'Canada',
            'IN': 'India', 'DE': 'Germany', 'FR': 'France', 'ES': 'Spain',
            'GR': 'Greece', 'JP': 'Japan', 'PT': 'Portugal', 'BR': 'Brazil'
        }

        df['company_location'] = df['company_location'].map(lambda x: country_map.get(x, x))
        
        top_countries = df['company_location'].value_counts().nlargest(15).index.tolist()
        df['company_location'] = df['company_location'].apply(
            lambda x: x if x in top_countries else "OTHER"
        )

        exp_map = {'EN': 'Entry-level', 'MI': 'Mid-level', 'SE': 'Senior', 'EX': 'Executive'}
        size_map = {'S': 'Small', 'M': 'Medium', 'L': 'Large'}

        df['experience_level'] = df['experience_level'].map(exp_map)
        df['company_size'] = df['company_size'].map(size_map)

        # Save copy and return the actual dataframe
        df.to_csv(output_path, index=False)
        logger.info(f"Cleaned data saved to {output_path}")
        
        return df

    except Exception as e:
        logger.error(f"Cleaning failed: {e}")
        raise