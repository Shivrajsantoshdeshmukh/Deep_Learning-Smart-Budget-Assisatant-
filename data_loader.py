import pandas as pd
from datetime import datetime
from typing import Tuple

class BankDataLoader:
    def __init__(self, data_path: str):
        self.data_path = data_path
        self.required_columns = {
            'date', 'amount', 'description', 'transaction_type'
        }
        
    def load_data(self) -> pd.DataFrame:
        """Load and validate transaction data from CSV"""
        df = pd.read_csv(self.data_path)

        # Validate CSV columns
        if not self.required_columns.issubset(df.columns):
            missing = self.required_columns - set(df.columns)
            raise ValueError(
                f"CSV validation failed. Missing columns: {missing}. "
                f"File contains: {list(df.columns)}"
            )

        # Coerce types
        # date: handle strings or datetimes
        if not pd.api.types.is_datetime64_any_dtype(df['date']):
            df['date'] = df['date'].apply(self._parse_date)

        # amount: numeric
        df['amount'] = pd.to_numeric(df['amount'], errors='coerce').fillna(0.0)

        # description: ensure string, fillna
        df['description'] = df['description'].astype(str).fillna("")

        # transaction_type normalize
        df['transaction_type'] = df['transaction_type'].astype(str).str.lower().str.strip()
        return df
    
    def _parse_date(self, date_str: str) -> datetime:
        """Parse date from multiple potential formats"""
        if isinstance(date_str, datetime):
            return date_str
        for fmt in ('%Y-%m-%d', '%d/%m/%Y', '%m/%d/%Y'):
            try:
                return datetime.strptime(str(date_str), fmt)
            except (ValueError, TypeError):
                continue
        # fallback to pandas parser
        dt = pd.to_datetime(date_str, errors='coerce')
        if pd.isna(dt):
            raise ValueError(f"Unknown date format: {date_str}")
        return dt.to_pydatetime()
    
    def categorize_transactions(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add expense categories based on transaction descriptions"""
        categories = {
            'food': ['restaurant', 'groceries', 'supermarket', 'purchase', 'dinner'],
            'bills': ['electricity', 'water', 'internet', 'subscription', 'bill'],
            'shopping': ['amazon', 'flipkart', 'myntra', 'shopping', 'order'],
            'entertainment': ['netflix', 'movie', 'concert', 'tickets'],
            'utilities': ['internet', 'water', 'electricity']
        }
        
        # ensure description
        df['description'] = df['description'].astype(str).fillna("")
        df['category'] = 'other'
        for category, keywords in categories.items():
            mask = df['description'].str.lower().str.contains('|'.join(keywords), na=False)
            df.loc[mask, 'category'] = category
            
        return df