import os
import h5py
from matplotlib import pyplot as plt
from scipy.signal import resample
import numpy as np
import pandas as pd

# Utility functions for data processing
def zscore_normalize(matrix, baseline=None, factor=1.0):
    if baseline is None:
        baseline = matrix
    mean = baseline.mean(axis=1, keepdims=True)
    std = baseline.std(axis=1, keepdims=True)
    return z_normalize(matrix, mean, std) * factor

def z_normalize(matrix, mean, std):
    if mean is None:
        mean = matrix.mean(axis=1, keepdims=True)
    if std is None:
        std = matrix.std(axis=1, keepdims=True)
    return (matrix - mean) / std

def scale_data(data, min_val=0.0, max_val=255.0):
    """
    Scale data to a specified range.
    """
    data_min = data.min()
    data_max = data.max()
    scaled_data = (data - data_min) / (data_max - data_min) * (max_val - min_val) + min_val
    return scaled_data.astype(np.float32)

def downsample(matrix, original_sr, target_sr):
    # Calculate the number of points in the output signal
    n_samples = matrix.shape[1]
    new_n_samples = int(n_samples * target_sr / original_sr)

    # Apply resample to each channel (row) in the matrix
    resampled_matrix = np.zeros((matrix.shape[0], new_n_samples))

    for i in range(matrix.shape[0]):
        resampled_matrix[i, :] = resample(matrix[i, :], new_n_samples)

    return resampled_matrix

def downsample_naive(matrix, original_sr, target_sr, max=False):
    """Downsample the matrix to a target sampling rate."""
    # Calculate downsampling factor
    downsample_factor = int(original_sr / target_sr)

    if max:
        # Create a copy of the matrix
        temp = matrix.copy()
        # Reshape matrix to get segments of length downsample_factor
        n_segments = temp.shape[1] // downsample_factor
        temp = temp[:, :n_segments * downsample_factor].reshape(temp.shape[0], n_segments, downsample_factor)
        # Take max along last axis (within each segment)
        temp = temp.max(axis=2)
        return temp

        #return matrix[:, ::downsample_factor].max(axis=1)
        # Downsample by taking every nth sample
    else:
        return matrix[:, ::downsample_factor]

def parse_file_name(file, extension=".h5"):
    parts = file.replace(extension,'').split("_")
    file_nr = int(parts[-1])
    subject_id = int(parts[-2])
    task_type = None
    if parts[0] == "rest":
        task_type = "rest"
    else:
        task_type = "_".join(parts[1:-2])

    return subject_id, task_type, file_nr

class data_file:
    def __init__(self, path):
        self.path = path

        #get the file name from the path and remove the extension
        fname = os.path.basename(path)
        fname = os.path.splitext(fname)[0]

        #split path by  _ into a list
        subject_id, task_type, file_nr = parse_file_name(fname)
        self.subject_id = subject_id
        self.task_type = task_type
        self.part = file_nr

        self.name = f"{self.task_type}_{self.subject_id}_{self.part}"
        self.fname = fname
        self.path = path

    def get_dataset_name(self):
        filename_wihout_dir = os.path.basename(self.path)
        temp = filename_wihout_dir.split('_')[:-1]
        dataset_name = "_".join(temp)
        return dataset_name

    def load_data(self):
        with h5py.File(self.path, 'r') as f:
            dataset_name = self.get_dataset_name()
            matrix = f.get(dataset_name)[()]
            return matrix

    def load_and_window_data(self, window_ratio:float=0.2, overlap:float=0.2, normalize:bool=True, norm_baseline=None, normalize_factor=1.0):
        """Load data and apply windowing.

        Args:
            window_ratio: Size of window in seconds (default 0.2)
            overlap: Overlap ratio between windows (default 0.5)

        Returns:
            List of window matrices
        """
        matrix = self.load_data()
        if normalize:
            matrix = zscore_normalize(matrix, baseline=norm_baseline, factor=normalize_factor)

        window_samples = int(matrix.shape[1] * window_ratio)  # total columns times window size
        stride = int(window_samples * (1 - overlap))

        # Calculate number of windows
        n_samples = matrix.shape[1]
        n_windows = (n_samples - window_samples) // stride + 1

        windows = []
        for i in range(n_windows):
            start = i * stride
            end = start + window_samples
            window = matrix[:, start:end]
            windows.append(window)

        return windows

    def __repr__(self):
        return f"data_file(name={self.name}, path={self.path})"

class subject_data:
    """Class to hold data files for a subject and a specific task type."""
    def __init__(self, subject_id, data_files:list[data_file]):
        self.subject_id = subject_id
        #sort data files by part
        self.data_files = sorted(data_files, key=lambda x: int(x.part))
        self.name = data_files[0].get_dataset_name()
        self.task_type = data_files[0].task_type

    def add_data_file(self, data_file:data_file):
        """Add a data file to the subject data."""
        if data_file.subject_id != self.subject_id:
            raise ValueError("Data file subject ID does not match subject data ID.")

        if data_file.task_type != self.task_type:
            raise ValueError("Data file task type does not match subject data task type.")

        self.data_files.append(data_file)
        self.data_files = sorted(self.data_files, key=lambda x: int(x.part))

    def __repr__(self):
        return f"subject_data(subject_id={self.subject_id}, task_type={self.task_type}, num_files={len(self.data_files)})"

    def __len__(self):
        return len(self.data_files)

    def __enumerate__(self):
        return enumerate(self.data_files)

    def __getitem__(self, index):
        return self.data_files[index]

class data_set:
    """Class to hold data files for a specific dataset (training or test) and data type (cross or intra). """

    def __init__(self, path, is_training:bool, t_classification:str):
        # dset_type is either 'cross' or 'intra'
        if t_classification not in ['cross', 'intra']:
            raise ValueError("classification type must be either 'cross' or 'intra'")
        self.t_classification = t_classification
        self.path = path
        self.subjects = []
        self.is_training = is_training
        self.name = os.path.basename(path)
        self.__list_files__()

    def __add_data_file__(self, file_buffer_dict, path:str):
        data_file_obj = data_file(path)
        subject_id = data_file_obj.subject_id
        task_type = data_file_obj.task_type
        key = f"{subject_id}_{task_type}"
        if key not in file_buffer_dict:
            file_buffer_dict[key] = subject_data(subject_id, [data_file_obj])
        else:
            file_buffer_dict[key].add_data_file(data_file_obj)

    def __list_files__(self):
        buffer = {}
        #load all files in the path
        for file in os.listdir(self.path):
            if file.endswith(".h5"):
                self.__add_data_file__(buffer, os.path.join(self.path, file))

        self.subjects = []
        for key, subject_data in buffer.items():
            self.subjects.append(subject_data)
        self.subjects = sorted(self.subjects, key=lambda x: x.name)

    def list_subjects(self):
        """List all subjects in the dataset."""
        subjects = set()
        for subject_data in self.subjects:
            subjects.add(subject_data.subject_id)
        return sorted(subjects)

    def list_task_types(self):
        """List all task types in the dataset."""
        task_types = set()
        for subject_data in self.subjects:
            task_types.add(subject_data.task_type)
        return sorted(task_types)

    def load_all(self, window_ratio:float=0.2, overlap:float=0.2, normalize:bool=True, norm_baseline=None, normalize_factor=1.0):
        tasks = self.list_task_types()
        subjects = self.list_subjects()

        data = []
        labels = []
        subj_ids = []

        for subject_id in subjects:
            for tasks in tasks:
                files = self.find_by_subject_and_task(subject_id, tasks)
                for file in files:
                    windows = file.load_and_window_data(window_ratio=window_ratio, overlap=overlap, normalize=normalize, norm_baseline=norm_baseline, normalize_factor=normalize_factor)
                    data.extend(windows)
                    labels.extend([tasks] * len(windows))
                    subj_ids.extend([subject_id] * len(windows))

        return np.array(data), np.array(labels), np.array(subj_ids)

    def load_grouped(self, window_ratio:float=0.2, overlap:float=0.2, normalize:bool=True, norm_baseline=None, normalize_factor=1.0):
        tasks = self.list_task_types()
        subjects = self.list_subjects()

        data = []

        for subject_id in subjects:
            for task in tasks:
                files = self.find_by_subject_and_task(subject_id, task)
                for file in files:
                    windows = file.load_and_window_data(window_ratio=window_ratio, overlap=overlap, normalize=normalize, norm_baseline=norm_baseline, normalize_factor=normalize_factor)
                    windows = np.array(windows)
                    data.append([subject_id, task, windows])

        return data


    def find_by_subject_and_task(self, subject_id:int, task_type:str):
        """Find all subject data matching the subject ID and task type."""
        for subject_data in self.subjects:
            if subject_data.subject_id == subject_id and subject_data.task_type == task_type:
                return subject_data
        return None

    def get_normalization_baseline(self, task_type:str='rest'):

        rest_data = []
        for subject_data in self.subjects:
                for file in subject_data.data_files:
                    if not file.task_type == task_type:
                        continue
                    matrix = file.load_data()
                    rest_data.append(matrix)

        if not rest_data:
            return None

        return np.mean(np.stack(rest_data), axis=0)

    def load_data_all(self,downsample_fs=250, normalize=True, norm_baseline=None):
        data_and_label = []

        for subject_data in self.subjects:
            #subject_id = subject_data.subject_id
            for i, file in enumerate(subject_data.data_files):

                task_id = file.task_type
                task_data = file.load_data()

                if normalize:
                    task_data = zscore_normalize(task_data, baseline=norm_baseline, factor=1.0)

                if downsample_fs >= 0:
                    task_data = downsample(task_data, 2034, 250)

                data_and_label.append((task_data, task_id))
        return data_and_label

    def __len__(self):
        return len(self.subjects)

    def __enumerate__(self):
        return enumerate(self.subjects)

    def __repr__(self):
        return f"data_set(name={self.name}, classification={self.t_classification})"

    def summarize(self):
        """Print a summary of the dataset."""
        print(f"Dataset: {self.name}")
        print(f"Classification: {self.t_classification}")
        print(f"Number of subjects: {len(self.subjects)}")

        unique_subjects = self.list_subjects()
        print(f"Unique subjects: {unique_subjects}")

        total_files = sum(len(subject_data) for subject_data in self.subjects)
        print(f"Total number of files: {total_files}")

        summary = []
        for subject_data in self.subjects:
            summary.append(f"  {subject_data.name}, Number of files: {len(subject_data)}")

        summary.sort()
        for line in summary:
            print(line)

class data_set_list:

    """Class to hold multiple datasets."""
    def __init__(self):
        self.data_folder = "Final Project data"
        self.cross_folder = os.path.join(self.data_folder, "Cross")
        self.intra_folder = os.path.join(self.data_folder, "Intra")

    def list_data_sets(self):
        self.data_sets = []
        folders = [self.cross_folder, self.intra_folder]

        for folder in folders:
            classification_type = os.path.basename(folder).lower()
            for subfolder in os.listdir(folder):
                subfolder_path = os.path.join(folder, subfolder)
                if not os.path.isdir(subfolder_path):
                    continue

                is_training = subfolder.lower() == "train"
                dataset = data_set(subfolder_path, is_training, classification_type)
                self.data_sets.append(dataset)

    def __len__(self):
        return len(self.data_sets)

    def __getitem__(self, index):
        return self.data_sets[index]

    def get_dataset(self, classification_type: str, name: str) -> data_set:
        """Returns the dataset with the specified name and classification type."""
        for ds in self.data_sets:
            if ds.name == name and ds.t_classification == classification_type:
                return ds
        return None
    def __repr__(self):
        return f"data_set_list(num_datasets={len(self.data_sets)})"

class image_exporter:
    def __init__(self, base_folder:str):
        self.path = base_folder

    def export_dataset(self, classification_type:str, is_train:bool=True, show_annotations:bool=True, normalize:bool=True, norm_baseline=None, downsample_fs=250, downsample_max:bool= True, notes=None):
        if is_train:
            dataset_type = "train"
        else:
            dataset_type = "test"

        ds_list = data_set_list()
        ds_list.list_data_sets()
        #enumerate the files in the dataset
        ds = ds_list.get_dataset(classification_type, dataset_type)

        #create subfolders for classification type and dataset type if not exist
        base_folder = os.path.join(self.path, classification_type, dataset_type)
        if not os.path.exists(base_folder):
            os.makedirs(base_folder)
        self.export_folder = base_folder
        if notes:
            notes_file = os.path.join(base_folder, "_info.txt")
            with open(notes_file, 'w') as f:
                f.write(notes)

        for subject_data in ds.subjects:
            subject_id = subject_data.subject_id
            for i, file in enumerate(subject_data.data_files):
                #task_id = file.task_type
                task_data = file.load_data()

                if normalize:
                    task_data = zscore_normalize(task_data, baseline=norm_baseline, factor=1.0)

                if downsample_fs >= 0:
                    task_data = downsample(task_data, 2034, 250)

                fig, ax = plt.subplots(figsize=(10, 5))
                img = ax.imshow(task_data, aspect='auto', cmap='viridis')

                if show_annotations:
                    ax.set_title(f'Subject {subject_id} - Task Data')
                    ax.set_xlabel('Time')
                    ax.set_ylabel('Channels')
                    fig.colorbar(img, ax=ax, fraction=0.046, pad=0.04)
                else:
                    ax.axis('off')  # Turn off the axes
                    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)  # Remove margins

                plt.tight_layout()
                save_path = os.path.join(base_folder, f'{file.fname}.png')
                plt.savefig(save_path)
                plt.close(fig)

    def list_images(folder:str, extension:str=".png"):
        """Import a dataset from a folder."""
        images = []
        paths = []
        tasks = []
        subjects = []
        file_nrs = []

        for file in os.listdir(folder):
            if file.endswith(extension):
                img_path = os.path.join(folder, file)
                paths.append(img_path)

                parts = parse_file_name(file, extension)
                subjects.append(parts[0])
                tasks.append(parts[1])
                file_nrs.append(parts[2])

        return zip(paths, tasks, subjects, file_nrs)

def load_data_scope(dataset='intra', data_class='train'):
    ds_list = data_set_list()
    ds_list.list_data_sets()
    ds = ds_list.get_dataset(dataset, data_class)

    # List of 32 training recordings (each np.ndarray of shape (248, 35624))
    data = []
    labels = []
    subject_ids = []
    tasks = ds.list_task_types()
    subjects = ds.list_subjects()
    #print(f"Found {len(subjects)} subjects and {len(tasks)} tasks in the dataset. Total files: {len(subjects) * len(tasks)*8}")
    for subject_id in subjects:
        for task in tasks:
            files = ds.find_by_subject_and_task(subject_id, task)

            for file in files:
                #print(f"Loading file: {subject_id}, {task}, {file.path}")
                matrix = file.load_data()
                data.append(matrix)
                labels.append(task)
                subject_ids.append(subject_id)
    return data, labels, subject_ids

def generate_statistics(scope):
    """
    Generate statistics for MEG data matrices.

    Args:
        scope: List of [dataset, data_class] pairs to process

    Returns:
        stats_df: DataFrame with raw statistics
        aggregated_stats: DataFrame with statistics for normalization (by subject, task, and global).
    """
    # Initialize statistics dataframe
    columns = ['subject_id', 'file_no', 'task', 'mean', 'stdev', 'min', 'max']
    stats_df = pd.DataFrame(columns=columns)

    # First pass: load data and compute overall statistics
    for dataset, data_class in scope:
        data, labels, subject_ids = load_data_scope(dataset, data_class)
        dlen = len(data)

        for i in range(dlen):
            subject_id = subject_ids[i]
            task = labels[i]
            file_no = i % 8
            matrix = data[i]

            # Compute statistics for this matrix
            avg = matrix.mean()
            stdev = matrix.std()
            min_val = matrix.min()
            max_val = matrix.max()

            # Create a new row as a dictionary
            new_row = {
                'subject_id': subject_id,
                'file_no': file_no,
                'task': task,
                'mean': avg,
                'stdev': stdev,
                'min': min_val,
                'max': max_val
            }

            stats_df = pd.concat([stats_df, pd.DataFrame([new_row])], ignore_index=True)

    # Initialize aggregated statistics dataframe
    stat_columns = ['column', 'column_value', 'mean', 'stdev', 'min', 'max']
    aggregated_stats = pd.DataFrame(columns=stat_columns)

    # Calculate statistics for subject-wise and task-wise normalization
    for col in ['subject_id', 'task']:
        for value in stats_df[col].unique():
            # Get all rows for this value
            mask = stats_df[col] == value
            rows = stats_df[mask]

            # Calculate overall statistics for this value
            mean_value = rows['mean'].mean()
            stdev_value = rows['mean'].std()

            min_value = rows['min'].min()
            max_value = rows['max'].max()

            # Create a new row for the statistics
            new_stat_row = {
                'column': col,
                'column_value': value,
                'mean': mean_value,
                'stdev': stdev_value,
                'min': min_value,
                'max': max_value
            }

            aggregated_stats = pd.concat([aggregated_stats, pd.DataFrame([new_stat_row])], ignore_index=True)

    # Calculate global statistics
    global_mean = stats_df['mean'].mean()
    global_std = stats_df['mean'].std()  # Using std of means for consistency
    global_min = stats_df['min'].min()
    global_max = stats_df['max'].max()

    global_row = {
        'column': 'global',
        'column_value': 'all',
        'mean': global_mean,
        'stdev': global_std,
        'min': global_min,
        'max': global_max
    }

    aggregated_stats = pd.concat([aggregated_stats, pd.DataFrame([global_row])], ignore_index=True)

    return stats_df, aggregated_stats

def normalize_per_channel(matrix):
    mean = matrix.mean(axis=1, keepdims=True)
    std = matrix.std(axis=1, keepdims=True)
    std = np.where(std < 1e-10, 1.0, std)

    return (matrix - mean) / std