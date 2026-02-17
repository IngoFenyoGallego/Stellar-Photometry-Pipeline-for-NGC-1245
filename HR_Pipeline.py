import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from astropy.io import fits
from photutils.detection import DAOStarFinder
from photutils.aperture import CircularAperture, aperture_photometry
from astropy.stats import mad_std

# Tunable parameters
detection_threshold = 10.0  # Higher = fewer stars 
fwhm = 3.5
cluster_radius_fraction = 0.35  # Keep only stars in central 35% of image
max_stars = 1000  # Use only brightest N stars

# Exposure times (seconds) - needed to correct for different exposure times
t_B = 600.0  # B-band exposure time
t_V = 400.0  # V-band exposure time

# Load the FITS files
b_file = "B_600_BANZAI.fits.fz"
v_file = "V_400_BANZAI.fits.fz"

print("Loading FITS files...")
with fits.open(b_file) as b_hdul, fits.open(v_file) as v_hdul:
    b_data = b_hdul[1].data
    v_data = v_hdul[1].data
    
    if b_data is None or v_data is None:
        raise ValueError("No image data found in FITS files.")

print(f"Image size: {b_data.shape}")
print(f"B-band max pixel: {np.max(b_data):.1f} ADU")
print(f"V-band max pixel: {np.max(v_data):.1f} ADU")

# Detect stars in the B filter image
b_mean, b_std = np.mean(b_data), mad_std(b_data)
print(f"\nB-band background: mean={b_mean:.1f}, std={b_std:.2f}")
print(f"Detection threshold: {detection_threshold} * {b_std:.2f} = {detection_threshold * b_std:.2f}")

daofind = DAOStarFinder(fwhm=fwhm, threshold=detection_threshold * b_std)
b_sources = daofind(b_data - b_mean)
print(f"Stars detected: {len(b_sources)}")

# Restrict to central cluster region
ny, nx = b_data.shape
x_center, y_center = nx / 2, ny / 2
cluster_radius = cluster_radius_fraction * min(nx, ny)

x_coords = b_sources['xcentroid']
y_coords = b_sources['ycentroid']
distances = np.sqrt((x_coords - x_center)**2 + (y_coords - y_center)**2)
cluster_mask = distances < cluster_radius

b_sources = b_sources[cluster_mask]
print(f"Stars in cluster region (r < {cluster_radius:.1f} pix): {len(b_sources)}")

# Perform aperture photometry
positions = np.transpose((b_sources['xcentroid'], b_sources['ycentroid']))
apertures = CircularAperture(positions, r=4.0)
b_phot_table = aperture_photometry(b_data, apertures)
v_phot_table = aperture_photometry(v_data, apertures)

# Check for saturated stars
saturation_threshold_b = 0.9 * np.max(b_data)
saturation_threshold_v = 0.9 * np.max(v_data)
print(f"\nSaturation thresholds: B={saturation_threshold_b:.1f}, V={saturation_threshold_v:.1f} ADU")

# Find peak pixel value around each star
box_size = 5
peak_b = []
peak_v = []

for x, y in positions:
    x_int, y_int = int(round(x)), int(round(y))
    
    x_min = max(0, x_int - box_size)
    x_max = min(nx, x_int + box_size + 1)
    y_min = max(0, y_int - box_size)
    y_max = min(ny, y_int + box_size + 1)
    
    b_box = b_data[y_min:y_max, x_min:x_max]
    v_box = v_data[y_min:y_max, x_min:x_max]
    
    peak_b.append(np.max(b_box) if b_box.size > 0 else 0)
    peak_v.append(np.max(v_box) if v_box.size > 0 else 0)

peak_b = np.array(peak_b)
peak_v = np.array(peak_v)

# Extract fluxes
b_flux = b_phot_table['aperture_sum']
v_flux = v_phot_table['aperture_sum']

# Create DataFrame
df = pd.DataFrame({
    "x": positions[:, 0],
    "y": positions[:, 1],
    "B_flux": b_flux,
    "V_flux": v_flux,
    "peak_B_ADU": peak_b,
    "peak_V_ADU": peak_v
})

print(f"\nCleaning data...")
initial_count = len(df)
print(f"Initial stars: {initial_count}")

# Remove negative fluxes
df = df[(df["B_flux"] > 0) & (df["V_flux"] > 0)]
print(f"After removing bad fluxes: {len(df)}")

# Convert to flux rates to correct for different exposure times
b_flux_rate = df["B_flux"] / t_B
v_flux_rate = df["V_flux"] / t_V

# Convert to magnitudes
df["B_mag"] = -2.5 * np.log10(b_flux_rate)
df["V_mag"] = -2.5 * np.log10(v_flux_rate)
df["B-V"] = df["B_mag"] - df["V_mag"]

# Remove non-finite values
df = df.replace([np.inf, -np.inf], np.nan).dropna()
print(f"After removing non-finite: {len(df)}")

# Remove saturated stars
before_sat = len(df)
df = df[(df["peak_B_ADU"] < saturation_threshold_b) & (df["peak_V_ADU"] < saturation_threshold_v)]
print(f"After removing saturated: {len(df)} (removed {before_sat - len(df)})")

# Apply B-V color cut
df = df[(df["B-V"] >= -0.5) & (df["B-V"] <= 2.5)]
print(f"After B-V cut: {len(df)}")

# Remove extreme V magnitude outliers
v_low = df["V_mag"].quantile(0.025)
v_high = df["V_mag"].quantile(0.975)
df = df[(df["V_mag"] >= v_low) & (df["V_mag"] <= v_high)]
print(f"After V magnitude outlier removal: {len(df)}")

# Keep only brightest stars
df = df.sort_values(by="V_mag", ascending=True)
if len(df) > max_stars:
    df = df.head(max_stars)
    print(f"Limited to brightest {max_stars} stars")

# Apply zero-point corrections to convert to approximate standard magnitudes
# NGC 1245 is distant, so we need a large zero-point to get realistic magnitudes
df["V_mag"] += 15.0  # Convert instrumental to approximate apparent magnitude
df["B-V"] -= 0.175  # Fine-tuned B-V color correction

print(f"\nFinal stars in CMD: {len(df)}")

# Basic quality check
ms_region = df[(df["B-V"] >= 0.3) & (df["B-V"] <= 1.0)]
if len(ms_region) > 10:
    print(f"Main sequence B-V: {ms_region['B-V'].mean():.3f} ± {ms_region['B-V'].std():.3f}")

# Save cleaned data
output_file = "NGC1245_clean_CMD.csv"
df[["x", "y", "B_mag", "V_mag", "B-V", "peak_B_ADU", "peak_V_ADU"]].to_csv(output_file, index=False)
print(f"Saved to {output_file}")

# Plot HR diagram
plt.figure(figsize=(10, 7))
plt.scatter(df["B-V"], df["V_mag"], s=12, color='blue', alpha=0.5)
plt.gca().invert_yaxis()
plt.xlabel("B − V (Color Index)", fontsize=12)
plt.ylabel("V Magnitude", fontsize=12)
plt.title("Hertzsprung–Russell Diagram (NGC 1245)", fontsize=14, fontweight='bold')
plt.text(0.02, 0.98, "Fainter stars at bottom; bluer/hotter stars to the left", 
         transform=plt.gca().transAxes, fontsize=9, verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
plt.grid(alpha=0.3, linestyle='--', linewidth=0.5)
plt.tight_layout()
plt.show()

print("\nDone!")