from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F
from pyspark.ml import Transformer

class ProductFeatureTransformer(Transformer):
    def _transform(self, df: DataFrame) -> DataFrame:
        required_columns = ["RowId", "SalesTimestamp", "ProductId", "Store", "Quantity", "Level4", "Level1", "ProductColorId"]
        missing_cols = [col for col in required_columns if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        # Ensure timestamp
        df = df.withColumn("SalesTimestamp", F.to_timestamp("SalesTimestamp"))

        # Use window partitioned by ProductId
        w_product = Window.partitionBy("ProductId")

        df = df.withColumn('ProductPopularity', F.count("*").over(w_product)) \
               .withColumn('FirstSaleDate', F.min('SalesTimestamp').over(w_product)) \
               .withColumn('ProductAgeDays', F.datediff(F.col('SalesTimestamp'), F.col('FirstSaleDate'))) \
               .withColumn('ProductAgeGroup',
                    F.when(F.col('ProductAgeDays') <= 30, 'New')
                     .when(F.col('ProductAgeDays') <= 180, 'Medium')
                     .when(F.col('ProductAgeDays') <= 365, 'Old')
                     .otherwise('Very Old')
                ) \
               .withColumn('ProductPopularityGroup',
                    F.when(F.col('ProductPopularity') <= 100, 'Rare')
                     .when(F.col('ProductPopularity') <= 1000, 'Common')
                     .when(F.col('ProductPopularity') <= 5000, 'Popular')
                     .otherwise('Top Seller')
                ) \
               .withColumn('Level1_Level4Combo', F.concat_ws('_', F.col('Level1'), F.col('Level4'))) \
               .withColumn('QuantityGroup',
                    F.when(F.col('Quantity') <= 1, 'Very Low')
                     .when(F.col('Quantity') <= 5, 'Low')
                     .when(F.col('Quantity') <= 10, 'Medium')
                     .otherwise('High')
                )
        
        # Color popularity safely using window over ProductColorId
        w_color = Window.partitionBy("ProductColorId")
        df = df.withColumn("ColorPopularity", F.count("*").over(w_color)) \
               .withColumn("ColorPopularityGroup",
                    F.when(F.col("ColorPopularity") <= 100, 'RareColor')
                     .when(F.col("ColorPopularity") <= 1000, 'CommonColor')
                     .when(F.col("ColorPopularity") <= 5000, 'PopularColor')
                     .otherwise('TopColor')
                )

        return df
