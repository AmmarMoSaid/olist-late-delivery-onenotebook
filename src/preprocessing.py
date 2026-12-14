"""Clean and merge the raw Olist files, then save train/test to data/processed.

Run from the project folder:  python src/preprocessing.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
raw_path = ROOT / "data" / "raw"
processed_path = ROOT / "data" / "processed"


def main():
    df_customers = pd.read_csv(f"{raw_path}/olist_customers_dataset.csv")
    df_items = pd.read_csv(f"{raw_path}/olist_order_items_dataset.csv")
    df_payments = pd.read_csv(f"{raw_path}/olist_order_payments_dataset.csv")
    df_orders = pd.read_csv(f"{raw_path}/olist_orders_dataset.csv")
    df_products = pd.read_csv(f"{raw_path}/olist_products_dataset.csv")
    df_sellers = pd.read_csv(f"{raw_path}/olist_sellers_dataset.csv")
    df_translation = pd.read_csv(f"{raw_path}/product_category_name_translation.csv")

    tables = {
        'customers': df_customers, 'orders': df_orders, 'items': df_items,
        'payments': df_payments, 'products': df_products, 'sellers': df_sellers
    }

    def quality_report():
        return pd.DataFrame({
            name: {
                'rows': len(df),
                'missing_values': df.isna().sum().sum(),
                'duplicated_rows': df.duplicated().sum()
            }
            for name, df in tables.items()
        }).T

    print('Before cleaning:')
    print(quality_report())

    for name, df in tables.items():
        missing = df.isna().sum()
        if missing.sum() > 0:
            print(f'\n{name}:')
            print(missing[missing > 0])

    print('\nProducts with weight = 0:', (df_products['product_weight_g'] == 0).sum())
    print('Payments with 0 installments:', (df_payments['payment_installments'] == 0).sum())

    # A product cannot weigh 0 g: treat it as missing (imputed later).
    df_products['product_weight_g'] = df_products['product_weight_g'].replace(0, np.nan)

    # A payment has at least 1 installment.
    df_payments['payment_installments'] = df_payments['payment_installments'].replace(0, 1)

    print('After cleaning:')
    print(quality_report())
    print('Products with weight = 0:', (df_products['product_weight_g'] == 0).sum())
    print('Payments with 0 installments:', (df_payments['payment_installments'] == 0).sum())

    date_columns = [
        'order_purchase_timestamp',
        'order_delivered_customer_date',
        'order_estimated_delivery_date'
    ]

    for col in date_columns:
        df_orders[col] = pd.to_datetime(df_orders[col], errors='coerce')

    orders = df_orders[
        df_orders['order_status'].eq('delivered')
    ].copy()

    orders = orders.dropna(subset=[
        'order_purchase_timestamp',
        'order_delivered_customer_date',
        'order_estimated_delivery_date'
    ])

    orders['is_late'] = (
        orders['order_delivered_customer_date'] >
        orders['order_estimated_delivery_date']
    ).astype(int)

    print('Orders available for training:', orders.shape)
    print(orders['is_late'].value_counts())

    # Check: orders delivered ON the estimated date but counted as late,
    orders['is_late'] = (
        orders['order_delivered_customer_date'].dt.normalize()
        > orders['order_estimated_delivery_date'].dt.normalize()
    ).astype(int)

    print('Late orders:', orders['is_late'].sum())

    orders['purchase_hour'] = orders['order_purchase_timestamp'].dt.hour
    orders['purchase_dayofweek'] = orders['order_purchase_timestamp'].dt.dayofweek
    orders['purchase_month'] = orders['order_purchase_timestamp'].dt.month

    orders['estimated_delivery_days'] = (
        orders['order_estimated_delivery_date'] -
        orders['order_purchase_timestamp']
    ).dt.total_seconds() / (24 * 60 * 60)

    # Add product and seller information to each order item.
    items = df_items.merge(
        df_products,
        on='product_id',
        how='left',
        validate='many_to_one'
    )
    items = items.merge(
        df_sellers[['seller_id', 'seller_state']],
        on='seller_id',
        how='left',
        validate='many_to_one'
    )

    # Translate product categories when a translation is available.
    items = items.merge(
        df_translation,
        on='product_category_name',
        how='left',
        validate='many_to_one'
    )

    items['product_category'] = (
        items['product_category_name_english']
        .fillna(items['product_category_name'])
        .fillna('unknown')
    )

    # Purchase time is used to calculate the shipping deadline duration.
    items = items.merge(
        orders[['order_id', 'order_purchase_timestamp']],
        on='order_id',
        how='inner',
        validate='many_to_one'
    )

    items['shipping_limit_date'] = pd.to_datetime(
        items['shipping_limit_date'],
        errors='coerce'
    )

    items['shipping_limit_days'] = (
        items['shipping_limit_date'] -
        items['order_purchase_timestamp']
    ).dt.total_seconds() / (24 * 60 * 60)

    def get_mode(series):
        modes = series.dropna().mode()
        if len(modes) == 0:
            return 'unknown'
        return modes.iloc[0]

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
        seller_state=('seller_state', get_mode)
    ).reset_index()

    print('Item features:', item_features.shape)

    payment_features = df_payments.groupby('order_id').agg(
        payment_value=('payment_value', 'sum'),
        payment_installments=('payment_installments', 'max'),
        payment_type=('payment_type', get_mode)
    ).reset_index()

    print('Payment features:', payment_features.shape)

    customer_features = df_customers[
        ['customer_id', 'customer_state']
    ].drop_duplicates('customer_id')

    model_df = orders[
        [
            'order_id',
            'customer_id',
            'order_purchase_timestamp',
            'is_late',
            'purchase_hour',
            'purchase_dayofweek',
            'purchase_month',
            'estimated_delivery_days'
        ]
    ].copy()

    model_df = model_df.merge(
        customer_features,
        on='customer_id',
        how='left',
        validate='many_to_one'
    )

    model_df = model_df.merge(
        item_features,
        on='order_id',
        how='left',
        validate='one_to_one'
    )

    model_df = model_df.merge(
        payment_features,
        on='order_id',
        how='left',
        validate='one_to_one'
    )

    print('Final dataset shape:', model_df.shape)
    print('Unique orders:', model_df['order_id'].nunique())
    print('Rows:', len(model_df))

    X = model_df.drop(columns=[
        'order_id',
        'customer_id',
        'order_purchase_timestamp',
        'is_late'
    ])

    y = model_df['is_late']

    print('Features shape:', X.shape)
    print('Target shape:', y.shape)
    print('\nTarget distribution:')
    print(y.value_counts())
    print('\nMissing values:')
    print(X.isnull().sum())

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print('X_train:', X_train.shape)
    print('X_test:', X_test.shape)
    print('y_train:', y_train.shape)
    print('y_test:', y_test.shape)

    processed_path.mkdir(parents=True, exist_ok=True)

    X_train.assign(is_late=y_train).to_csv(f"{processed_path}/train.csv", index=False)
    X_test.assign(is_late=y_test).to_csv(f"{processed_path}/test.csv", index=False)

    print("Saved train.csv and test.csv to", processed_path)


def build_preprocessor(X_train):
    """Return the unfitted preprocessor. Fit it on the training data only."""
    numeric_features = X_train.select_dtypes(include='number').columns.tolist()
    categorical_features = X_train.select_dtypes(exclude='number').columns.tolist()

    numeric_preprocessor = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median'))
    ])

    categorical_preprocessor = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ('num', numeric_preprocessor, numeric_features),
        ('cat', categorical_preprocessor, categorical_features)
    ])

    return preprocessor


if __name__ == "__main__":
    main()
