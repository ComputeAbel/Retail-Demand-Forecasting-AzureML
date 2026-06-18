from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.ml import Transformer
from pyspark.sql.window import Window


class StoreFeatureTransformer(Transformer):
    def _transform(self, df: DataFrame) -> DataFrame:
        required_columns = ["RowId", "Store", "StoreLocation", "StoreType", "Level4"]
        missing_cols = [col for col in required_columns if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")

        df = df.withColumn("IsDowntown", F.when(F.col("StoreLocation") == "Downtown", 1).otherwise(0)) \
               .withColumn("IsMall", F.when(F.col("StoreType") == "Mall", 1).otherwise(0))

        w_store = Window.partitionBy("Store")
        df = df.withColumn("StorePopularity", F.count("*").over(w_store)) \
               .withColumn("StoreLevel4Combo", F.concat_ws("_", F.col("Store"), F.col("Level4")))

        return df
