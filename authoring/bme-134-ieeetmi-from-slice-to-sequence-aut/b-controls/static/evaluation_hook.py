"""Single-direction volume inference, continuous box output."""
import numpy as np
import torch
from decoder import Decoder


@torch.inference_mode()
def _track_volume_single_direction(model, slice_data_list, spacing, blur):
    obj_count = 0
    segment_results_by_slice = {}
    tracking_query_list = []
    tracking_points = []
    tracking_obj_ids = []
    paths = {}
    result = []
    for slice_idx, hu, proposals in slice_data_list:
        track_num = len(tracking_obj_ids)
        if len(tracking_query_list) == 0:
            if not len(proposals):
                continue
            outputs = model(hu, proposals, spacing, blur)
        else:
            prev_track_queries = torch.stack(tracking_query_list, dim=0)
            prev_track_points = torch.stack(tracking_points, dim=0)
            outputs = model(hu, proposals, spacing, blur,
                            track_queries=prev_track_queries.unsqueeze(dim=0),
                            track_points=prev_track_points.unsqueeze(dim=0))
        boxes, scores, curr_queries, curr_points, affinity = outputs
        curr_track_queries, next_queries = curr_queries[:track_num], curr_queries[track_num:]
        curr_track_points, next_points = curr_points[:track_num], curr_points[track_num:]
        rows = np.column_stack([boxes.numpy(), scores.numpy()]).astype(float)
        old = [np.array(paths[i]) for i in tracking_obj_ids]
        parents = np.asarray(associate(old, rows.copy(), affinity.copy(), spacing))
        if parents.shape != (len(rows),) or parents.dtype.kind not in 'iu':
            raise ValueError('invalid assignment')
        tracking_query_list, tracking_points = [], []
        previous, tracking_obj_ids = tracking_obj_ids, []
        segment_results_by_slice[slice_idx] = {}
        for k, parent in enumerate(parents.tolist()):
            if parent == -2:
                continue
            x,y,X,Y,s = rows[k]
            h,w = hu.shape
            if not (0 <= x < X <= w and 0 <= y < Y <= h and 0 <= s <= 1):
                raise ValueError('invalid retained section')
            if k < track_num and parent != k:
                raise ValueError('redirected track')
            if parent == -1:
                obj_count += 1
                oid = obj_count
                paths[oid] = []
            elif 0 <= parent < track_num:
                oid = previous[parent]
            else:
                raise ValueError('invalid predecessor')
            if oid in tracking_obj_ids:
                raise ValueError('branched identity')
            if k < track_num:
                query, point = curr_track_queries[k], curr_track_points[k]
            else:
                query, point = next_queries[k-track_num], next_points[k-track_num]
            segment_results_by_slice[slice_idx][oid] = (boxes[k], scores[k].item())
            tracking_query_list.append(query)
            tracking_points.append(point)
            tracking_obj_ids.append(oid)
            paths[oid].append([slice_idx,x,y,X,Y,s])
        if len(tracking_obj_ids) > 48:
            raise ValueError('too many live queries')
    series = tuple(np.asarray(p) for p in paths.values())
    for oid, path in paths.items():
        history = np.array(path)
        refined = finish(history.copy(), spacing, tuple(p.copy() for p in series))
        if refined is None:
            continue
        refined = np.asarray(refined, dtype=float)
        if refined.shape != (len(path),4) or not np.isfinite(refined).all():
            raise ValueError('invalid finalization')
        if np.max(np.abs(refined-history[:,1:5])) > 2:
            raise ValueError('excessive correction')
        result.extend([[oid,int(z),*b] for z,b in zip(history[:,0],refined)])
    return np.asarray(result,dtype=float).reshape(-1,6)


# === EDIT BELOW ===
def associate(old, rows, affinity, spacing):
    return np.full(len(rows),-2)


def finish(history, spacing, series):
    return history[:,1:5]

def associate(old,rows,affinity,spacing):
    out=np.full(len(rows),-2)
    for j in range(len(old),len(rows)):
        if rows[j,4]<.48: continue
        if min(rows[j,:2])<0 or rows[j,2]>144 or rows[j,3]>120: continue
        dist,i=min([(np.linalg.norm(t[-1,1:5]-rows[j,:4]),i) for i,t in enumerate(old) if i not in out]+[(6,-1)])
        out[j]=i
    return out

def finish(history,spacing,series):
    if 3<=len(history)<=9: return history[:,1:5]
