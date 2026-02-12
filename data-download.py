import databento as db
import pandas as pd
from datetime import datetime, timezone, timedelta
import time
import os
import json
import warnings
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("DATABENTO_API_KEY")
DATASET = "GLBX.MDP3"
SCHEMA = "trades"
SYMBOLS = ["MGC.FUT"]

# MGC (Micro Gold) futures started trading on May 6, 2019
START_DATE = datetime(2019, 5, 6, tzinfo=timezone.utc)

# End date: yesterday (February 11, 2026)
END_DATE = datetime(2026, 2, 11, tzinfo=timezone.utc)

CHUNK_DAYS = 7

print("="*70)
print("MGC FUTURES RAW DATA DOWNLOAD")
print("="*70)
print(f"📅 Date range: {START_DATE.date()} → {END_DATE.date()}")
print(f"📊 Total period: {(END_DATE - START_DATE).days} days")
print(f"📦 Chunk size: {CHUNK_DAYS} days")
print(f"🎯 Symbol: {SYMBOLS[0]} (parent symbol - includes all contract rolls)")
print("="*70 + "\n")

client = db.Historical(API_KEY)

failed_chunks = []  # Track failures
degraded_days = set()  # Track degraded data quality days

def download_chunk(start_dt, end_dt, retries=5):
    """Download a single chunk with retry logic and degraded data detection"""
    for attempt in range(retries):
        try:
            # Capture warnings to detect degraded data
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                
                data = client.timeseries.get_range(
                    dataset=DATASET,
                    schema=SCHEMA,
                    stype_in="parent",
                    symbols=SYMBOLS,
                    start=start_dt,
                    end=end_dt,
                )
                
                # Check for degraded warnings
                for warning in w:
                    if "degraded" in str(warning.message).lower():
                        print(f"🔴 DEGRADED DATA: {warning.message}")
                        degraded_days.add(str(warning.message))
                
            df = data.to_df()
            print(f"✅ {start_dt.date()} → {end_dt.date()} | {len(df):,} trades")

            # Save the chunk immediately
            chunk_file = f"chunk_{start_dt.strftime('%Y%m%d')}_{end_dt.strftime('%Y%m%d')}.parquet"
            df.to_parquet(chunk_file, compression="zstd")
            print(f"   💾 Saved: {chunk_file}")

            return df

        except Exception as e:
            error_msg = str(e)
            print(f"⚠️ Attempt {attempt+1}/{retries} failed: {error_msg}")
            
            if attempt < retries - 1:
                sleep_time = 5 * (attempt + 1)
                print(f"   ⏳ Retrying in {sleep_time} seconds...")
                time.sleep(sleep_time)
    
    # All retries failed
    print(f"❌ FAILED: {start_dt.date()} → {end_dt.date()}")
    failed_chunks.append((start_dt, end_dt))
    return pd.DataFrame()

# Download all chunks
print("🚀 Starting download...\n")
current_start = START_DATE
chunk_count = 0
estimated_chunks = ((END_DATE - START_DATE).days // CHUNK_DAYS) + 1

while current_start < END_DATE:
    current_end = min(current_start + timedelta(days=CHUNK_DAYS), END_DATE)
    chunk_count += 1
    print(f"[Chunk {chunk_count}/{estimated_chunks}]")
    download_chunk(current_start, current_end)
    current_start = current_end
    time.sleep(1)  # Rate limiting

# Download summary
print("\n" + "="*70)
print("DOWNLOAD SUMMARY")
print("="*70)

if failed_chunks:
    print(f"⚠️ {len(failed_chunks)} chunks failed:")
    for start, end in failed_chunks:
        print(f"   - {start.date()} → {end.date()}")
else:
    print("✅ All chunks downloaded successfully!")

if degraded_days:
    print(f"\n🔴 {len(degraded_days)} degraded data warnings detected")
    print("   (See degraded_days.txt for details)")

# Combine all chunks into final file
print("\n" + "="*70)
print("COMBINING CHUNKS")
print("="*70)

chunk_files = sorted([f for f in os.listdir('.') if f.startswith('chunk_') and f.endswith('.parquet')])

if chunk_files:
    print(f"📂 Found {len(chunk_files)} chunk files\n")
    
    # Read all chunks
    print("📥 Reading chunks into memory...")
    dfs = []
    for i, chunk_file in enumerate(chunk_files, 1):
        if i % 50 == 0:  # Progress indicator
            print(f"   Read {i}/{len(chunk_files)} chunks...")
        df_chunk = pd.read_parquet(chunk_file)
        dfs.append(df_chunk)
    
    print(f"✅ All chunks loaded\n")
    
    print("🔗 Concatenating...")
    final_df = pd.concat(dfs, ignore_index=True)
    del dfs  # Free memory
    
    print(f"📊 Raw data: {len(final_df):,} trades\n")
    
    # Sort by timestamp
    print("🔄 Sorting by timestamp...")
    final_df = final_df.sort_values('ts_event').reset_index(drop=True)
    print("✅ Sorted\n")
    
    # Validate timestamp integrity
    print("🔍 Validating timestamp integrity...")
    time_deltas = final_df['ts_event'].diff()
    negative_deltas = (time_deltas < pd.Timedelta(0)).sum()
    
    if negative_deltas > 0:
        print(f"🔴 ERROR: {negative_deltas} timestamp regressions detected!")
    else:
        print(f"✅ Timestamps are monotonic")
    
    max_gap = time_deltas.max()
    gaps_over_1hr = (time_deltas > pd.Timedelta(hours=1)).sum()
    print(f"   • Max time gap: {max_gap}")
    print(f"   • Gaps > 1 hour: {gaps_over_1hr}")
    print()
    
    # Deduplication
    print("🧹 Deduplicating trades...")
    initial_count = len(final_df)
    
    # Determine deduplication columns
    dedup_cols = ['ts_event', 'price', 'size']
    optional_cols = ['side', 'instrument_id', 'action', 'order_id']
    
    for col in optional_cols:
        if col in final_df.columns:
            dedup_cols.append(col)
    
    if len(dedup_cols) == 3:
        print(f"⚠️ Using minimal deduplication (ts_event, price, size)")
        print(f"   This may remove legitimate trades!")
    else:
        print(f"✅ Using columns: {', '.join(dedup_cols)}")
    
    final_df = final_df.drop_duplicates(subset=dedup_cols, keep="first")
    duplicates_removed = initial_count - len(final_df)
    
    if duplicates_removed > 0:
        print(f"   Removed: {duplicates_removed:,} duplicates ({duplicates_removed/initial_count*100:.2f}%)")
    else:
        print(f"   No duplicates found")
    print()
    
    # Add date column
    final_df['date'] = pd.to_datetime(final_df['ts_event']).dt.date
    
    # Save raw dataset
    output_file = f"mgc_trades_raw_20190506_20260211.parquet"
    print(f"💾 Saving raw dataset...")
    final_df.to_parquet(output_file, compression="zstd")
    
    # Statistics
    print("\n" + "="*70)
    print("DATASET STATISTICS")
    print("="*70)
    print(f"📄 File: {output_file}")
    print(f"📊 Total trades: {len(final_df):,}")
    print(f"📅 Date range: {final_df['ts_event'].min()} → {final_df['ts_event'].max()}")
    print(f"💾 File size: {os.path.getsize(output_file) / (1024**2):.2f} MB")
    print(f"📆 Unique days: {final_df['date'].nunique()}")
    print(f"📈 Avg trades/day: {len(final_df) / final_df['date'].nunique():,.0f}")
    
    # Volume regime analysis
    trades_per_week = final_df.groupby(pd.to_datetime(final_df['ts_event']).dt.to_period('W')).size()
    print(f"\n📊 Volume Regime Analysis:")
    print(f"   • Min trades/week: {trades_per_week.min():,}")
    print(f"   • Max trades/week: {trades_per_week.max():,}")
    print(f"   • Explosion ratio: {trades_per_week.max() / trades_per_week.min():.1f}x")
    
    # Save metadata
    metadata = {
        'pipeline_version': '1.0',
        'generated_at': datetime.now(timezone.utc).isoformat(),
        'start_date': START_DATE.isoformat(),
        'end_date': END_DATE.isoformat(),
        'total_trades': int(len(final_df)),
        'duplicates_removed': int(duplicates_removed),
        'unique_days': int(final_df['date'].nunique()),
        'chunks_downloaded': len(chunk_files),
        'chunks_failed': len(failed_chunks),
        'timestamp_regressions': int(negative_deltas),
        'large_time_gaps': int(gaps_over_1hr),
        'deduplication_columns': dedup_cols,
        'degraded_warnings_count': len(degraded_days),
        'dataset': DATASET,
        'schema': SCHEMA,
        'symbols': SYMBOLS,
        'file_size_mb': round(os.path.getsize(output_file) / (1024**2), 2)
    }
    
    with open('mgc_trades_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"\n💾 Metadata: mgc_trades_metadata.json")
    
    # Save degraded warnings
    if degraded_days:
        with open('degraded_days.txt', 'w') as f:
            f.write("DEGRADED DATA WARNINGS\n")
            f.write("="*70 + "\n\n")
            for warning in degraded_days:
                f.write(f"{warning}\n")
        print(f"🔴 Degraded warnings: degraded_days.txt")
    
    # Cleanup
    print("\n" + "="*70)
    user_input = input("🗑️ Delete individual chunk files? (y/n): ").strip().lower()
    if user_input == 'y':
        for f in chunk_files:
            os.remove(f)
        print(f"✅ Deleted {len(chunk_files)} chunk files")
    
    # Final warnings
    print("\n" + "="*70)
    print("⚠️  CRITICAL: RAW DATA ONLY - NOT ML-READY!")
    print("="*70)
    print("\nREQUIRED POST-PROCESSING BEFORE TRAINING:")
    print("  1. Query Databento metadata API for complete degraded day list")
    print("  2. Remove or flag degraded days")
    print("  3. Detect contract rolls using volume/OI dominance")
    print("  4. Build continuous contract OR train per-contract")
    print("  5. Convert to time/volume/dollar bars")
    print("  6. Normalize for regime changes (47x volume explosion!)")
    print("  7. Implement leak-free labeling")
    print("\n⛔ DO NOT train models on this raw trade data directly!")
    print("\n✨ Raw data ingestion complete!")
    
else:
    print("❌ No chunks to combine")