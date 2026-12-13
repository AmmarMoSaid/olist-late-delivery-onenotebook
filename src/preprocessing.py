from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

RAW_PATH = Path(__file__).resolve().parent.parent / 'data' / 'raw'


def read(name):
    return pd.read_csv(RAW_PATH / f'{name}.csv')


def get_mode(series):
    modes = series.dropna().mode()
    return modes.iloc[0] if len(modes) else 'unknown'


def load_data():
    """Load, clean and merge the tables. Returns X, y."""
    customers = read('olist_customers_dataset')
    orders = read('olist_orders_dataset')
    items = read('olist_order_items_dataset')
    payments = read('olist_order_payments_dataset')
    products = read('olist_products_dataset')
    sellers = read('olist_sellers_dataset')
    translation = read('product_category_name_translation')

    # Cleaning
    products['product_weight_g'] = products['product_weight_g'].replace(0, np.nan)
    payments['payment_installments'] = payments['payment_installments'].replace(0, 1)

    # Target
    dates = ['order_purchase_timestamp', 'order_delivered_customer_date',
             'order_estimated_delivery_date']
    for col in dates:
        orders[col] = pd.to_datetime(orders[col], errors='coerce')
    orders = orders[orders['order_status'] == 'delivered'].dropna(subset=dates).copy()

    # Delivery on the estimated day counts as on time
    orders['is_late'] = (
        orders['order_delivered_customer_date'].dt.normalize()
        > orders['order_estimated_delivery_date'].dt.normalize()
    ).astype(int)

    # Time features
    purchase = orders['order_purchase_timestamp']
    orders['purchase_hour'] = purchase.dt.hour
    orders['purchase_dayofweek'] = purchase.dt.dayofweek
    orders['purchase_month'] = purchase.dt.month
    orders['estimated_delivery_days'] = (
        orders['order_estimated_delivery_date'] - purchase
    ).dt.total_seconds() / 86400

    # Item features (one row per order)
    items = items.merge(products, on='product_id', how='left')
    items = items.merge(sellers[['seller_id', 'seller_state']], on='seller_id', how='left')
    items = items.merge(translation, on='product_category_name', how='left')
    items['product_category'] = (
        items['product_category_name_english']
        .fillna(items['product_category_name'])
        .fillna('unknown')
    )
    items = items.merge(orders[['order_id', 'order_purchase_timestamp']], on='order_id')
    items['shipping_limit_days'] = (
        pd.to_datetime(items['shipping_limit_date'], errors='coerce')
        - items['order_purchase_timestamp']
    ).dt.total_seconds() / 86400

    item_features = items.groupby('order_id').agg(
        total_items=('order_item_id', 'count'),
        total_price=('price', 'sum'),
        total_freight=('freight_value', 'sum'),
        avg_product_weight_g=('product_weight_g', 'mean'),
        avg_product_length_cm=('product_length_cm', 'mean'),
        avg_product_height_cm=('product_height_cm', 'mean'),
        avg_product_width_cm=('product_width_cm', 'mean'),
        avg_shipping_limit_days=('shipping_limit_days', 'mean'),
        product_category=('product_category', get_mode),
        seller_state=('seller_state', get_mode),
    ).reset_index()

    payment_features = payments.groupby('order_id').agg(
        payment_value=('payment_value', 'sum'),
        payment_installments=('payment_installments', 'max'),
        payment_type=('payment_type', get_mode),
    ).reset_index()

    # Merge
    df = orders[['order_id', 'customer_id', 'order_purchase_timestamp', 'is_late',
                 'purchase_hour', 'purchase_dayofweek', 'purchase_month',
                 'estimated_delivery_days']]
    df = df.merge(customers[['customer_id', 'customer_state']], on='customer_id', how='left')
    df = df.merge(item_features, on='order_id', how='left')
    df = df.merge(payment_features, on='order_id', how='left')

    X = df.drop(columns=['order_id', 'customer_id', 'order_purchase_timestamp', 'is_late'])
    y = df['is_late']
    return X, y


def build_preprocessor(X):
    """Imputation and one-hot encoding (no scaling)."""
    numeric = X.select_dtypes(include='number').columns.tolist()
    categorical = X.select_dtypes(exclude='number').columns.tolist()

    return ColumnTransformer([
        ('num', SimpleImputer(strategy='median'), numeric),
        ('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
        ]), categorical),
    ])