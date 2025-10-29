import pandas as pd

# โหลดไฟล์เทรนต้นฉบับ
df = pd.read_csv("Dataset/Sleep_data__nonorm_ML2568.csv")

# ลบคอลัมน์ target ออก (เราจะทำนายมัน)
target_col = ['f_slp:fitbit_sleep_summary_rapids_avgefficiencymain_norm:allday',
              'f_slp:fitbit_sleep_summary_rapids_sumdurationasleepmain_norm:allday',
              'f_slp:fitbit_sleep_summary_rapids_sumdurationasleepmain:allday',
              'f_slp:fitbit_sleep_summary_rapids_avgefficiencymain:allday']

for col in target_col:
    if col in df.columns:
        df = df.drop(columns=[col])

# สุ่มเลือก 5 แถวแรกเป็นตัวอย่าง input
example_df = df.sample(5, random_state=42)

# เซฟไฟล์สำหรับ upload บนเว็บ
example_df.to_csv("sleep_input_example.csv", index=False)

print("✅ Created sleep_input_example.csv successfully!")
