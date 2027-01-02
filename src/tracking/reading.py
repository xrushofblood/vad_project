"""From the features of one snapshot to what it says of every component (industreal_state_tracking, 9.1, 9.2, 10.14 and 11.3)."""
import cv2
import numpy as np

LOOSE, MOUNTED, NO_STATE = 0, 1, -1      # state of a patch and of a region
CONNECTIVITY = 8                         # patches touching also by a corner (industreal_perception, Section 10)


def read_patches(features, vectors, classes, states, chunk=900):
    """
    Type and state of every patch: those of its most similar example (margin 0).
    features (h, w, D); vectors (P, D) unit vectors, torch tensor; classes, states (P,) of every example.
    """
    import torch

    flat = torch.nn.functional.normalize(torch.as_tensor(features, device=vectors.device).reshape(-1, features.shape[-1]), dim=1)
    nearest = torch.cat([(part @ vectors.T).argmax(dim=1) for part in flat.split(chunk)]).cpu().numpy().reshape(features.shape[:2])
    return classes[nearest], states[nearest]


def regions(types, states, class_names, kit):
    """Every region of the pieces of the kit in one snapshot: type, mask, number of patches and state (the one with more votes)."""
    found = []
    for part in [name for name in class_names if name in kit]:
        n, labels = cv2.connectedComponents((types == class_names.index(part)).astype(np.uint8), connectivity=CONNECTIVITY)
        for k in range(1, n):
            mask = labels == k
            found.append({"type": part, "mask": mask, "patches": int(mask.sum()), "state": vote(states[mask])})
    return found


def vote(states):
    """Loose or mounted, what more patches say; no state when the votes are equal."""
    mounted, loose = int((states == MOUNTED).sum()), int((states == LOOSE).sum())
    return NO_STATE if mounted == loose else MOUNTED if mounted > loose else LOOSE


def grow(mask):
    """A mask with the patches around it, also by a corner."""
    return cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)


def largest(found):
    """The region with most patches, None if there is none."""
    return max(found, key=lambda r: r["patches"], default=None)


def mounted_regions(found, part, kit):
    """The mounted regions of a type that count: if the kit has one copy, only the largest region of any state, when it is mounted."""
    of_part = [r for r in found if r["type"] == part]
    if kit[part] == 1 and of_part:
        of_part = [largest(of_part)]
    return [r for r in of_part if r["state"] == MOUNTED]


def seen_in_place(found, component, assembly):
    """
    True if the piece of a component is mounted and touches the piece it is mounted on. If that piece has one copy in the kit, all its
    mounted regions are the same object and count (when the largest one is mounted); otherwise only its largest mounted region.
    """
    parts, neighbour = assembly.where[component]
    pieces = [r for part in parts for r in mounted_regions(found, part, assembly.kit)]
    if neighbour is None:
        return bool(pieces)
    touched = mounted_regions(found, neighbour, assembly.kit)
    if not touched:
        return False
    if assembly.kit[neighbour] == 1:
        touched = [r for r in found if r["type"] == neighbour and r["state"] == MOUNTED]
    else:
        touched = [largest(touched)]
    beside = grow(np.any([r["mask"] for r in touched], axis=0))
    return any((r["mask"] & beside).any() for r in pieces)


def count_pieces(found, component, assembly, shape):
    """How many copies of each countable piece a component has. A piece that touches another component recognised by it is left out."""
    main = lambda part: largest(mounted_regions(found, part, assembly.kit)) if part is not None else None
    parts, neighbour = assembly.where[component]
    near = np.zeros(shape, dtype=bool)                                        # first the piece of the component and the one it is mounted on
    for region in (main(parts[0]), main(neighbour)):
        if region is not None:
            near |= region["mask"]
    count = {}
    for part in assembly.needed[component]:                                   # each piece touches the ones before it (order of countable)
        patches, others = np.zeros(shape, dtype=np.uint8), np.zeros(shape, dtype=bool)
        for r in found:
            if r["type"] in assembly.types_with(part) and r["state"] == MOUNTED:
                patches[r["mask"]] = 1
        for other, (other_parts, touched) in assembly.where.items():
            if other != component and part in other_parts and main(touched) is not None:
                others |= main(touched)["mask"]
        n, joined = cv2.connectedComponents(patches, connectivity=CONNECTIVITY)
        touching = [joined == k for k in range(1, n) if ((joined == k) & grow(near)).any()]
        count[part] = sum(not (m & grow(others)).any() for m in touching)
        near = np.any(touching, axis=0) if touching else np.zeros(shape, dtype=bool)
    return count


def read_snapshot(found, assembly, shape):
    """
    What one snapshot says of every component: seen in its place, piece loose, all the copies of its piece loose, pieces counted.
    found: the regions; shape: rows and columns of the grid of patches.
    """
    seen = {c: seen_in_place(found, c, assembly) for c in assembly.where}
    root_seen = seen[assembly.root]
    in_view = root_seen and any(seen[c] for c, on in assembly.mounted_on.items() if on == assembly.root)
    loose = {}
    for c, part in assembly.loose.items():
        region = largest([r for r in found if r["type"] == part])
        loose[c] = root_seen and region is not None and region["state"] == LOOSE
    all_loose = {}
    for c in assembly.alternative:
        part = assembly.where[c][0][0]
        copies = sorted((r for r in found if r["type"] == part), key=lambda r: -r["patches"])[:assembly.kit[part]]
        all_loose[c] = in_view and len(copies) == assembly.kit[part] and all(r["state"] == LOOSE for r in copies)
    return {"seen": seen, "in_view": in_view, "loose": loose, "all_loose": all_loose,
            "count": {c: count_pieces(found, c, assembly, shape) for c in assembly.needed}}