from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.ml import Transformer

class TimestampFeatureTransformer(Transformer):
    def _transform(self, df: DataFrame) -> DataFrame:
        required_columns = ["RowId", "SalesTimestamp", "Discounted", "SalesQuarter"]
        missing_cols = [col for col in required_columns if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")

        df = df.withColumn("SalesTimestamp", F.to_timestamp("SalesTimestamp")) \
               .filter(F.col("SalesTimestamp").isNotNull()) \
               .withColumn("Hour", F.hour("SalesTimestamp")) \
               .withColumn("DayOfWeek", F.date_format("SalesTimestamp", "EEEE")) \
               .withColumn("IsWeekend", F.when(F.dayofweek("SalesTimestamp").isin(1, 7), 1).otherwise(0)) \
               .withColumn("TimeOfDay",
                    F.when(F.col("Hour") < 6, "night")
                     .when(F.col("Hour") < 12, "morning")
                     .when(F.col("Hour") < 18, "afternoon")
                     .otherwise("evening")
                ) \
               .withColumn("IsDiscountWeekend", F.col("Discounted") * F.col("IsWeekend")) \
               .withColumn("Covid", F.when(
                    (F.to_date("SalesTimestamp") >= F.to_date(F.lit("2020-02-01"))) &
                    (F.to_date("SalesTimestamp") <= F.to_date(F.lit("2022-02-28"))), 1).otherwise(0)) \
               .withColumn("HolidaySeason", F.when(F.col("SalesQuarter") == 4, 1).otherwise(0)) \
               .withColumn("ChristmasSeason", F.when(F.month("SalesTimestamp") == 12, 1).otherwise(0))

        return df
