import numpy as np
import json

def convert_to_serializable(obj):
    """Converts NumPy arrays to their equivalent Python objects."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_to_serializable(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_serializable(item) for item in obj]
    else:
        return obj

# Load the NumPy array from a .npy file
traffic_type_ratio_array = np.load('traffic_type_ratio.npy')
mean_array = np.load('mean.npy')

# Convert the arrays to JSON-compatible format
traffic_type_ratio_json = convert_to_serializable(traffic_type_ratio_array)
mean_json = convert_to_serializable(mean_array)

# Save the arrays as JSON files
with open('load_npy/traffic_type_ratio.json', 'w') as json_file:
    json.dump(traffic_type_ratio_json, json_file, indent=2)

with open('load_npy/mean.json', 'w') as json_file:
    json.dump(mean_json, json_file, indent=2)