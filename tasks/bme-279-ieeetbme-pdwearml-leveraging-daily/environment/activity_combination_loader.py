"""Within-subject activity fusion. No external data or labels."""
import numpy as np
import pandas as pd


class ActivityCombLoader:
    def __init__(self, records):
        self.records = records
        self.activity_ids = (9, 10, 11)
        self.common_patient_ids = [0]
        self.data_frames = {}
        for aid, r in zip(self.activity_ids, records):
            features = pd.DataFrame([r["rms"].mean(axis=0)]).add_suffix(f"_{aid}")
            self.data_frames[aid] = features, pd.Series([0]), pd.Series([0])

    def merge_horizontal(self):

        if not self.data_frames or not self.common_patient_ids:
            return None

        merged_features_list = []
        patient_ids_list = []
        severity_levels_list = []


        for patient_id in self.common_patient_ids:
            patient_data = []
            patient_severity = None
            for activity_id in self.activity_ids:
                features, patient_ids, severity_levels = self.data_frames[activity_id]
                patient_features = features[patient_ids == patient_id].copy()
                if patient_features.empty:
                    continue

                patient_data.append(patient_features)
                patient_severity = severity_levels[patient_ids == patient_id].values[0]
            if patient_data:
                merged_features = pd.concat(patient_data, axis=1)
                merged_features = merged_features.apply(lambda col: col.fillna(col.mean()), axis=0)
                patient_id_series = pd.Series([patient_id] * merged_features.shape[0], name='PatientID')
                patient_severity_series = pd.Series([patient_severity] * merged_features.shape[0],
                                                    name='Severity_Level')

                merged_features_list.append(merged_features)
                patient_ids_list.append(patient_id_series)
                severity_levels_list.append(patient_severity_series)

        if merged_features_list:
            final_merged_features = pd.concat(merged_features_list, axis=0).reset_index(drop=True)
            final_patient_ids = pd.concat(patient_ids_list, axis=0).reset_index(drop=True)
            final_severity_levels = pd.concat(severity_levels_list, axis=0).reset_index(drop=True)
        else:
            final_merged_features = pd.DataFrame()
            final_patient_ids = pd.Series(name='PatientID')
            final_severity_levels = pd.Series(name='Severity_Level')
        final_merged = pd.concat([final_merged_features, final_patient_ids, final_severity_levels], axis=1)

        return final_merged

    def reconstruct(self, merged):
        raise NotImplementedError("recover three tremor traces")
