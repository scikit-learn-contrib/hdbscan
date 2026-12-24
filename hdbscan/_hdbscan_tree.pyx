# distutils: define_macros=NPY_NO_DEPRECATED_API=NPY_1_7_API_VERSION
# cython: boundscheck=False
# cython: nonecheck=False
# cython: initializedcheck=False
# Tree handling (condensing, finding stable clusters) for hdbscan
# Authors: Leland McInnes
# License: 3-clause BSD

import numpy as np
cimport numpy as np
from libc.math cimport isfinite, isnan

cdef np.double_t INFTY = np.inf


cdef np.intp_t bfs_from_hierarchy(const np.double_t[:, :] hierarchy,
                                 np.intp_t bfs_root,
                                 np.intp_t num_points,
                                 np.intp_t[::1] result) noexcept nogil:
    """
    Perform a breadth first search on a tree in scipy hclust format. Writes
    the visited nodes to ``result`` and returns how many there are, or -1
    if a node id is out of range or the walk would overflow ``result``.
    """

    cdef np.intp_t next_to_visit = 0
    cdef np.intp_t num_found = 1
    cdef np.intp_t node

    result[0] = bfs_root
    while next_to_visit < num_found:
        node = result[next_to_visit]
        next_to_visit += 1
        if node < 0 or node - num_points >= hierarchy.shape[0]:
            return -1
        if node >= num_points:
            if num_found + 2 > result.shape[0]:
                return -1
            result[num_found] = <np.intp_t> hierarchy[node - num_points, 0]
            result[num_found + 1] = <np.intp_t> hierarchy[node - num_points, 1]
            num_found += 2

    return num_found


cdef inline np.intp_t surviving_size(const np.double_t[:, :] hierarchy,
                                     const np.intp_t[::1] tied_size,
                                     np.intp_t child,
                                     double distance,
                                     np.intp_t num_points,
                                     np.intp_t min_cluster_size) noexcept nogil:
    """
    Number of points below ``child`` that are still in a cluster once every
    merge at ``distance`` is undone. ``child`` is a child of a merge at
    ``distance``; if it was itself merged at that distance it comes apart too.
    """
    cdef np.intp_t size = 1

    if child >= num_points:
        if hierarchy[child - num_points, 2] == distance:
            return tied_size[child - num_points]
        size = <np.intp_t> hierarchy[child - num_points, 3]

    return size if size >= min_cluster_size else 0


cpdef np.ndarray condense_tree(np.ndarray[np.double_t, ndim=2] hierarchy,
                               np.intp_t min_cluster_size=10):
    """Condense a tree according to a minimum cluster size. This is akin
    to the runt pruning procedure of Stuetzle. The result is a much simpler
    tree that is easier to visualize. We include extra information on the
    lambda value at which individual points depart clusters for later
    analysis and computation.

    Merges at the same distance are undone together, so the result does not
    depend on the arbitrary order in which the hierarchy lists them.

    Parameters
    ----------
    hierarchy : ndarray (n_samples, 4)
        A single linkage hierarchy in scipy.cluster.hierarchy format.

    min_cluster_size : int, optional (default 10)
        The minimum size of clusters to consider. Smaller "runt"
        clusters are pruned from the tree.

    Returns
    -------
    condensed_tree : numpy recarray
        Effectively an edgelist with a parent, child, lambda_val
        and child_size in each row providing a tree structure.
    """

    cdef np.intp_t root
    cdef np.intp_t num_points
    cdef np.intp_t next_label
    cdef const np.double_t[:, :] hierarchy_view = hierarchy
    cdef np.intp_t[::1] node_list
    cdef np.intp_t[::1] sub_nodes
    cdef np.intp_t num_nodes
    cdef np.intp_t num_sub_nodes
    cdef np.intp_t i
    cdef np.intp_t j

    cdef np.ndarray[np.intp_t, ndim=1] relabel
    cdef np.ndarray[np.intp_t, ndim=1] leaves_from
    cdef np.ndarray[np.int8_t, ndim=1] ignore

    cdef np.intp_t node
    cdef np.intp_t sub_node
    cdef np.intp_t left
    cdef np.intp_t right
    cdef double distance
    cdef double lambda_value
    cdef np.intp_t left_count
    cdef np.intp_t right_count

    root = 2 * hierarchy.shape[0]
    num_points = root // 2 + 1
    next_label = num_points + 1

    if hierarchy.shape[1] != 4:
        raise ValueError("hierarchy is not a valid single linkage tree")

    node_list = np.empty(root + 1, dtype=np.intp)
    sub_nodes = np.empty(root + 1, dtype=np.intp)
    num_nodes = bfs_from_hierarchy(hierarchy_view, root, num_points, node_list)
    if num_nodes != root + 1:
        raise ValueError("hierarchy is not a valid single linkage tree")

    # Children precede their parent in the hierarchy, so one pass suffices.
    cdef np.intp_t[::1] tied_size = np.empty(hierarchy.shape[0], dtype=np.intp)
    for i in range(hierarchy.shape[0]):
        distance = hierarchy_view[i, 2]
        tied_size[i] = (
            surviving_size(hierarchy_view, tied_size, <np.intp_t> hierarchy_view[i, 0],
                           distance, num_points, min_cluster_size) +
            surviving_size(hierarchy_view, tied_size, <np.intp_t> hierarchy_view[i, 1],
                           distance, num_points, min_cluster_size))

    relabel = np.empty(root + 1, dtype=np.intp)
    relabel[root] = num_points
    # The cluster that points leave when they drop out at a node: the one that
    # existed before any merge at the node's distance was undone.
    leaves_from = np.empty(root + 1, dtype=np.intp)
    leaves_from[root] = num_points
    ignore = np.zeros(num_nodes, dtype=np.int8)

    cdef np.intp_t max_result_size = 2 * num_points
    cdef np.ndarray[np.intp_t, ndim=1] res_parent = np.empty(max_result_size, dtype=np.intp)
    cdef np.ndarray[np.intp_t, ndim=1] res_child = np.empty(max_result_size, dtype=np.intp)
    cdef np.ndarray[np.double_t, ndim=1] res_lambda = np.empty(max_result_size, dtype=np.double)
    cdef np.ndarray[np.intp_t, ndim=1] res_size = np.empty(max_result_size, dtype=np.intp)
    cdef np.intp_t pos = 0

    for i in range(num_nodes):
        node = node_list[i]
        if ignore[node] or node < num_points:
            continue

        left = <np.intp_t> hierarchy[node - num_points, 0]
        right = <np.intp_t> hierarchy[node - num_points, 1]
        distance = hierarchy_view[node - num_points, 2]
        if distance > 0.0:
            lambda_value = 1.0 / distance
        else:
            lambda_value = INFTY

        left_count = surviving_size(hierarchy_view, tied_size, left, distance,
                                    num_points, min_cluster_size)
        right_count = surviving_size(hierarchy_view, tied_size, right, distance,
                                     num_points, min_cluster_size)

        if left_count > 0 and right_count > 0:
            relabel[left] = next_label
            next_label += 1
            res_parent[pos] = relabel[node]; res_child[pos] = relabel[left]
            res_lambda[pos] = lambda_value; res_size[pos] = left_count
            pos += 1

            relabel[right] = next_label
            next_label += 1
            res_parent[pos] = relabel[node]; res_child[pos] = relabel[right]
            res_lambda[pos] = lambda_value; res_size[pos] = right_count
            pos += 1

        elif left_count == 0 and right_count == 0:
            num_sub_nodes = bfs_from_hierarchy(hierarchy_view, left, num_points, sub_nodes)
            for j in range(num_sub_nodes):
                sub_node = sub_nodes[j]
                if sub_node < num_points:
                    res_parent[pos] = leaves_from[node]; res_child[pos] = sub_node
                    res_lambda[pos] = lambda_value; res_size[pos] = 1
                    pos += 1
                ignore[sub_node] = True

            num_sub_nodes = bfs_from_hierarchy(hierarchy_view, right, num_points, sub_nodes)
            for j in range(num_sub_nodes):
                sub_node = sub_nodes[j]
                if sub_node < num_points:
                    res_parent[pos] = leaves_from[node]; res_child[pos] = sub_node
                    res_lambda[pos] = lambda_value; res_size[pos] = 1
                    pos += 1
                ignore[sub_node] = True

        elif left_count == 0:
            relabel[right] = relabel[node]
            num_sub_nodes = bfs_from_hierarchy(hierarchy_view, left, num_points, sub_nodes)
            for j in range(num_sub_nodes):
                sub_node = sub_nodes[j]
                if sub_node < num_points:
                    res_parent[pos] = leaves_from[node]; res_child[pos] = sub_node
                    res_lambda[pos] = lambda_value; res_size[pos] = 1
                    pos += 1
                ignore[sub_node] = True

        else:
            relabel[left] = relabel[node]
            num_sub_nodes = bfs_from_hierarchy(hierarchy_view, right, num_points, sub_nodes)
            for j in range(num_sub_nodes):
                sub_node = sub_nodes[j]
                if sub_node < num_points:
                    res_parent[pos] = leaves_from[node]; res_child[pos] = sub_node
                    res_lambda[pos] = lambda_value; res_size[pos] = 1
                    pos += 1
                ignore[sub_node] = True

        if left_count > 0:
            if left >= num_points and hierarchy_view[left - num_points, 2] == distance:
                leaves_from[left] = leaves_from[node]
            else:
                leaves_from[left] = relabel[left]
        if right_count > 0:
            if right >= num_points and hierarchy_view[right - num_points, 2] == distance:
                leaves_from[right] = leaves_from[node]
            else:
                leaves_from[right] = relabel[right]

    cdef np.ndarray result = np.empty(pos, dtype=[('parent', np.intp),
                                                   ('child', np.intp),
                                                   ('lambda_val', float),
                                                   ('child_size', np.intp)])
    result['parent'] = res_parent[:pos]
    result['child'] = res_child[:pos]
    result['lambda_val'] = res_lambda[:pos]
    result['child_size'] = res_size[:pos]
    return result


cpdef dict compute_stability(np.ndarray condensed_tree):

    cdef np.ndarray[np.double_t, ndim=1] result_arr

    cdef np.ndarray[np.intp_t, ndim=1] children
    cdef np.ndarray[np.intp_t, ndim=1] parents
    cdef np.ndarray[np.intp_t, ndim=1] sizes
    cdef np.ndarray[np.double_t, ndim=1] lambdas

    cdef np.intp_t row
    cdef np.intp_t child
    cdef np.intp_t parent
    cdef np.intp_t child_size
    cdef np.intp_t result_index
    cdef np.float64_t lambda_

    cdef np.ndarray[np.double_t, ndim=1] births_arr
    cdef np.double_t *births

    cdef np.intp_t largest_child = condensed_tree['child'].max()
    cdef np.intp_t smallest_cluster = condensed_tree['parent'].min()
    cdef np.intp_t num_clusters = (condensed_tree['parent'].max() -
                                   smallest_cluster + 1)

    if largest_child < smallest_cluster:
        largest_child = smallest_cluster

    births_arr = np.nan * np.ones(largest_child + 1, dtype=np.double)
    births = (<np.double_t *> births_arr.data)

    children = condensed_tree['child']
    parents = condensed_tree['parent']
    sizes = condensed_tree['child_size']
    lambdas = condensed_tree['lambda_val']

    for row in range(children.shape[0]):
        child = children[row]
        lambda_ = lambdas[row]
        if isnan(births[child]) or lambda_ < births[child]:
            births[child] = lambda_

    births[smallest_cluster] = 0.0

    result_arr = np.zeros(num_clusters, dtype=np.double)

    for i in range(condensed_tree.shape[0]):
        parent = parents[i]
        lambda_ = lambdas[i]
        child_size = sizes[i]
        result_index = parent - smallest_cluster

        result_arr[result_index] += (lambda_ - births[parent]) * child_size

    result_pre_dict = np.vstack((np.arange(smallest_cluster,
                                           condensed_tree['parent'].max() + 1),
                                 result_arr)).T

    return dict(result_pre_dict)


cdef list bfs_from_cluster_tree(np.ndarray tree, np.intp_t bfs_root):

    cdef list result
    cdef np.ndarray[np.intp_t, ndim=1] to_process

    result = []
    to_process = np.array([bfs_root], dtype=np.intp)

    while to_process.shape[0] > 0:
        result.extend(to_process.tolist())
        to_process = tree['child'][np.isin(tree['parent'], to_process)]

    return result


cdef max_lambdas(np.ndarray tree):

    cdef np.ndarray[np.intp_t, ndim=1] parents = tree['parent']
    cdef np.ndarray[np.double_t, ndim=1] lambdas = tree['lambda_val']
    cdef np.ndarray[np.double_t, ndim=1] deaths_arr

    cdef np.intp_t row
    cdef np.intp_t parent

    deaths_arr = np.zeros(parents.max() + 1, dtype=np.double)

    for row in range(parents.shape[0]):
        parent = parents[row]
        if lambdas[row] > deaths_arr[parent]:
            deaths_arr[parent] = lambdas[row]

    return deaths_arr


cdef class TreeUnionFind (object):

    cdef np.ndarray _data_arr
    cdef np.intp_t[:, ::1] _data
    cdef np.ndarray is_component

    def __init__(self, size):
        self._data_arr = np.zeros((size, 2), dtype=np.intp)
        self._data_arr.T[0] = np.arange(size)
        self._data = (<np.intp_t[:size, :2:1]> (
            <np.intp_t *> self._data_arr.data))
        self.is_component = np.ones(size, dtype=bool)

    cdef union_(self, np.intp_t x, np.intp_t y):
        cdef np.intp_t x_root = self.find(x)
        cdef np.intp_t y_root = self.find(y)

        if self._data[x_root, 1] < self._data[y_root, 1]:
            self._data[x_root, 0] = y_root
        elif self._data[x_root, 1] > self._data[y_root, 1]:
            self._data[y_root, 0] = x_root
        else:
            self._data[y_root, 0] = x_root
            self._data[x_root, 1] += 1

        return

    cdef find(self, np.intp_t x):
        if self._data[x, 0] != x:
            self._data[x, 0] = self.find(self._data[x, 0])
            self.is_component[x] = False
        return self._data[x, 0]

    cdef np.ndarray[np.intp_t, ndim=1] components(self):
        return self.is_component.nonzero()[0]


cpdef np.ndarray[np.intp_t, ndim=1] labelling_at_cut(
        np.ndarray linkage,
        np.double_t cut,
        np.intp_t min_cluster_size):
    """Given a single linkage tree and a cut value, return the
    vector of cluster labels at that cut value. This is useful
    for Robust Single Linkage, and extracting DBSCAN results
    from a single HDBSCAN run.

    Parameters
    ----------
    linkage : ndarray (n_samples, 4)
        The single linkage tree in scipy.cluster.hierarchy format.

    cut : double
        The cut value at which to find clusters.

    min_cluster_size : int
        The minimum cluster size; clusters below this size at
        the cut will be considered noise.

    Returns
    -------
    labels : ndarray (n_samples,)
        The cluster labels for each point in the data set;
        a label of -1 denotes a noise assignment.
    """

    cdef np.intp_t root
    cdef np.intp_t num_points
    cdef np.ndarray[np.intp_t, ndim=1] result_arr
    cdef np.ndarray[np.intp_t, ndim=1] unique_labels
    cdef np.ndarray[np.intp_t, ndim=1] cluster_size
    cdef np.intp_t *result
    cdef TreeUnionFind union_find
    cdef np.intp_t n
    cdef np.intp_t cluster
    cdef np.intp_t cluster_id

    root = 2 * linkage.shape[0]
    num_points = root // 2 + 1

    result_arr = np.empty(num_points, dtype=np.intp)
    result = (<np.intp_t *> result_arr.data)

    union_find = TreeUnionFind(<np.intp_t> root + 1)

    cluster = num_points
    for row in linkage:
        if row[2] < cut:
            union_find.union_(np.intp(row[0]), cluster)
            union_find.union_(np.intp(row[1]), cluster)
        cluster += 1

    cluster_size = np.zeros(cluster, dtype=np.intp)
    for n in range(num_points):
        cluster = union_find.find(n)
        cluster_size[cluster] += 1
        result[n] = cluster

    cluster_label_map = {-1: -1}
    cluster_label = 0
    unique_labels = np.unique(result_arr)

    for cluster in unique_labels:
        if cluster_size[cluster] < min_cluster_size:
            cluster_label_map[cluster] = -1
        else:
            cluster_label_map[cluster] = cluster_label
            cluster_label += 1

    for n in range(num_points):
        result[n] = cluster_label_map[result[n]]

    return result_arr


cdef np.ndarray[np.intp_t, ndim=1] do_labelling(
        np.ndarray tree,
        set clusters,
        dict cluster_label_map,
        np.intp_t allow_single_cluster,
        np.double_t cluster_selection_epsilon,
        np.intp_t match_reference_implementation):

    cdef np.intp_t root_cluster
    cdef np.ndarray[np.intp_t, ndim=1] result_arr
    cdef np.ndarray[np.intp_t, ndim=1] parent_array
    cdef np.ndarray[np.intp_t, ndim=1] child_array
    cdef np.ndarray[np.double_t, ndim=1] lambda_array
    cdef np.intp_t *result
    cdef TreeUnionFind union_find
    cdef np.intp_t parent
    cdef np.intp_t child
    cdef np.intp_t n
    cdef np.intp_t cluster
    cdef np.intp_t needs_lambda_lookup

    child_array = tree['child']
    parent_array = tree['parent']
    lambda_array = tree['lambda_val']

    root_cluster = parent_array.min()
    result_arr = np.empty(root_cluster, dtype=np.intp)
    result = (<np.intp_t *> result_arr.data)

    union_find = TreeUnionFind(parent_array.max() + 1)

    needs_lambda_lookup = (allow_single_cluster or match_reference_implementation)

    # Use typed numpy arrays for O(1) indexed lookup instead of O(T) scans.
    # Only allocated when the code paths that need them are active.
    cdef np.ndarray[np.double_t, ndim=1] child_lambda_arr
    cdef np.double_t *child_lambda
    cdef np.double_t parent_max_lam
    cdef np.ndarray[np.double_t, ndim=1] parent_max_lambda_arr

    if needs_lambda_lookup:
        child_lambda_arr = np.zeros(parent_array.max() + 1, dtype=np.double)
        child_lambda = <np.double_t *> child_lambda_arr.data
        parent_max_lambda_arr = np.zeros(parent_array.max() + 1, dtype=np.double)

    for n in range(tree.shape[0]):
        child = child_array[n]
        parent = parent_array[n]
        if needs_lambda_lookup:
            child_lambda[child] = lambda_array[n]
            if lambda_array[n] > parent_max_lambda_arr[parent]:
                parent_max_lambda_arr[parent] = lambda_array[n]
        if child not in clusters:
            union_find.union_(parent, child)

    for n in range(root_cluster):
        cluster = union_find.find(n)
        if cluster < root_cluster:
            result[n] = -1
        elif cluster == root_cluster:
            if len(clusters) == 1 and allow_single_cluster and cluster in cluster_label_map:
                if cluster_selection_epsilon != 0.0:
                    if child_lambda[n] >= 1.0 / cluster_selection_epsilon:
                        result[n] = cluster_label_map[cluster]
                    else:
                        result[n] = -1
                elif child_lambda[n] >= parent_max_lambda_arr[cluster]:
                    result[n] = cluster_label_map[cluster]
                else:
                    result[n] = -1
            else:
                result[n] = -1
        else:
            if match_reference_implementation:
                if child_lambda[n] > child_lambda[cluster]:
                    result[n] = cluster_label_map[cluster]
                else:
                    result[n] = -1
            else:
                result[n] = cluster_label_map[cluster]

    return result_arr


cdef get_probabilities(np.ndarray tree, dict cluster_map,
                       np.ndarray[np.intp_t, ndim=1] labels,
                       np.ndarray[np.double_t, ndim=1] deaths):
    cdef np.ndarray[np.double_t, ndim=1] result
    cdef np.ndarray[np.double_t, ndim=1] lambda_array
    cdef np.ndarray[np.intp_t, ndim=1] child_array
    cdef np.ndarray[np.intp_t, ndim=1] parent_array
    cdef np.intp_t root_cluster
    cdef np.intp_t n
    cdef np.intp_t point
    cdef np.intp_t cluster_num
    cdef np.intp_t cluster
    cdef np.double_t max_lambda
    cdef np.double_t lambda_

    child_array = tree['child']
    parent_array = tree['parent']
    lambda_array = tree['lambda_val']

    result = np.zeros(labels.shape[0])
    root_cluster = parent_array.min()

    for n in range(tree.shape[0]):
        point = child_array[n]
        if point >= root_cluster:
            continue

        cluster_num = labels[point]

        if cluster_num == -1:
            continue

        cluster = cluster_map[cluster_num]
        max_lambda = deaths[cluster]
        if max_lambda == 0.0 or not isfinite(lambda_array[n]):
            result[point] = 1.0
        else:
            lambda_ = min(lambda_array[n], max_lambda)
            result[point] = lambda_ / max_lambda

    return result


cpdef np.ndarray[np.double_t, ndim=1] outlier_scores(np.ndarray tree):
    """Generate GLOSH outlier scores from a condensed tree.

    Parameters
    ----------
    tree : numpy recarray
        The condensed tree to generate GLOSH outlier scores from

    Returns
    -------
    outlier_scores : ndarray (n_samples,)
        Outlier scores for each sample point. The larger the score
        the more outlying the point.
    """

    cdef np.ndarray[np.double_t, ndim=1] result
    cdef np.ndarray[np.double_t, ndim=1] deaths
    cdef np.ndarray[np.double_t, ndim=1] lambda_array
    cdef np.ndarray[np.intp_t, ndim=1] child_array
    cdef np.ndarray[np.intp_t, ndim=1] parent_array
    cdef np.intp_t root_cluster
    cdef np.intp_t n
    cdef np.intp_t point
    cdef np.intp_t parent
    cdef np.intp_t cluster
    cdef np.double_t lambda_max

    child_array = tree['child']
    parent_array = tree['parent']
    lambda_array = tree['lambda_val']

    deaths = max_lambdas(tree)
    root_cluster = parent_array.min()
    result = np.zeros(root_cluster, dtype=np.double)

    for n in range(tree.shape[0] - 1, -1, -1):
        cluster = child_array[n]
        parent = parent_array[n]
        
        if deaths[cluster] > deaths[parent]:
            deaths[parent] = deaths[cluster]

    for n in range(tree.shape[0]):
        point = child_array[n]
        if point >= root_cluster:
            continue

        cluster = parent_array[n]
        lambda_max = deaths[cluster]


        if lambda_max == 0.0 or not isfinite(lambda_array[n]):
            result[point] = 0.0
        else:
            result[point] = (lambda_max - lambda_array[n]) / lambda_max

    return result


cpdef np.ndarray get_stability_scores(np.ndarray labels, set clusters,
                                      dict stability, np.double_t max_lambda):

    cdef np.intp_t cluster_size
    cdef np.intp_t n

    # One O(n) pass to count all cluster sizes, instead of O(n) per cluster.
    cdef np.ndarray[np.intp_t, ndim=1] cluster_sizes
    cdef np.intp_t num_labels = len(clusters)
    if num_labels > 0:
        cluster_sizes = np.bincount(labels[labels >= 0], minlength=num_labels)
    else:
        cluster_sizes = np.zeros(0, dtype=np.intp)

    result = np.empty(num_labels, dtype=np.double)
    for n, c in enumerate(sorted(list(clusters))):
        cluster_size = cluster_sizes[n] if n < cluster_sizes.shape[0] else 0
        if np.isinf(max_lambda) or max_lambda == 0.0 or cluster_size == 0:
            result[n] = 1.0
        else:
            result[n] = stability[c] / (cluster_size * max_lambda)

    return result


cpdef dict _build_parent_to_children(np.ndarray cluster_tree):
    cdef dict result = {}
    cdef np.intp_t i, p, c
    cdef np.ndarray[np.intp_t, ndim=1] parents = cluster_tree['parent']
    cdef np.ndarray[np.intp_t, ndim=1] children = cluster_tree['child']
    for i in range(parents.shape[0]):
        p = parents[i]
        c = children[i]
        if p in result:
            (<list>result[p]).append(c)
        else:
            result[p] = [c]
    return result


cdef dict _build_child_lookup(np.ndarray cluster_tree):
    cdef dict result = {}
    cdef np.intp_t i
    cdef np.ndarray[np.intp_t, ndim=1] parents = cluster_tree['parent']
    cdef np.ndarray[np.intp_t, ndim=1] children = cluster_tree['child']
    cdef np.ndarray[np.double_t, ndim=1] lambdas = cluster_tree['lambda_val']
    for i in range(parents.shape[0]):
        result[children[i]] = (parents[i], lambdas[i])
    return result


cpdef list _bfs_from_dict(dict parent_to_children, np.intp_t bfs_root):
    cdef list result = []
    cdef list to_process = [bfs_root]
    cdef list next_level
    cdef np.intp_t node
    while to_process:
        result.extend(to_process)
        next_level = []
        for node in to_process:
            if node in parent_to_children:
                next_level.extend(<list>parent_to_children[node])
        # condense_tree numbers clusters in row order, so sorting keeps each
        # level in tree row order, as a full-tree scan per level would.
        next_level.sort()
        to_process = next_level
    return result


cpdef list _get_leaves_from_dict(dict parent_to_children, np.intp_t root):
    cdef list leaves = []
    cdef list stack = [root]
    cdef np.intp_t node
    while stack:
        node = stack.pop()
        if node in parent_to_children:
            # Push the children reversed so they pop in row order: leaves come
            # out in the same order as recurse_leaf_dfs.
            stack.extend(reversed(<list>parent_to_children[node]))
        else:
            leaves.append(node)
    return leaves


cdef np.intp_t _traverse_upwards_fast(dict child_lookup,
                                       np.double_t cluster_selection_epsilon,
                                       np.intp_t leaf,
                                       np.intp_t allow_single_cluster,
                                       np.intp_t root):
    cdef np.intp_t parent
    cdef np.double_t parent_eps
    cdef tuple info

    info = <tuple>child_lookup[leaf]
    parent = <np.intp_t>info[0]
    if parent == root:
        return parent if allow_single_cluster else leaf

    info = <tuple>child_lookup[parent]
    parent_eps = 1.0 / <np.double_t>info[1]
    if parent_eps > cluster_selection_epsilon:
        return parent
    return _traverse_upwards_fast(child_lookup, cluster_selection_epsilon,
                                   parent, allow_single_cluster, root)


cdef set _epsilon_search_fast(set leaves, dict child_lookup,
                               dict parent_to_children,
                               np.double_t cluster_selection_epsilon,
                               np.intp_t allow_single_cluster,
                               np.intp_t root):
    cdef list selected_clusters = []
    cdef set processed = set()
    cdef np.intp_t leaf, epsilon_child, sub_node
    cdef np.double_t eps
    cdef tuple info

    for leaf in leaves:
        info = <tuple>child_lookup[leaf]
        eps = 1.0 / <np.double_t>info[1]
        if eps < cluster_selection_epsilon:
            if leaf not in processed:
                epsilon_child = _traverse_upwards_fast(
                    child_lookup, cluster_selection_epsilon,
                    leaf, allow_single_cluster, root)
                selected_clusters.append(epsilon_child)
                for sub_node in _bfs_from_dict(parent_to_children, epsilon_child):
                    if sub_node != epsilon_child:
                        processed.add(sub_node)
        else:
            selected_clusters.append(leaf)

    return set(selected_clusters)


cpdef list recurse_leaf_dfs(np.ndarray cluster_tree, np.intp_t current_node):
    children = cluster_tree[cluster_tree['parent'] == current_node]['child']
    if len(children) == 0:
        return [current_node,]
    else:
        return sum([recurse_leaf_dfs(cluster_tree, child) for child in children], [])


cpdef list get_cluster_tree_leaves(np.ndarray cluster_tree):
    if cluster_tree.shape[0] == 0:
        return []
    root = cluster_tree['parent'].min()
    return _get_leaves_from_dict(_build_parent_to_children(cluster_tree), root)


cpdef np.intp_t traverse_upwards(np.ndarray cluster_tree, np.double_t cluster_selection_epsilon, np.intp_t leaf, np.intp_t allow_single_cluster):

    root = cluster_tree['parent'].min()
    parent = cluster_tree[cluster_tree['child'] == leaf]['parent'][0]
    if parent == root:
        if allow_single_cluster:
            return parent
        else:
            return leaf #return node closest to root

    parent_eps = 1/cluster_tree[cluster_tree['child'] == parent]['lambda_val'][0]
    if parent_eps > cluster_selection_epsilon:
        return parent
    else:
        return traverse_upwards(cluster_tree, cluster_selection_epsilon, parent, allow_single_cluster)


cpdef set epsilon_search(set leaves, np.ndarray cluster_tree, np.double_t cluster_selection_epsilon, np.intp_t allow_single_cluster):

    selected_clusters = list()
    processed = list()

    for leaf in leaves:
        eps = 1/cluster_tree['lambda_val'][cluster_tree['child'] == leaf][0]
        if eps < cluster_selection_epsilon:
            if leaf not in processed:
                epsilon_child = traverse_upwards(cluster_tree, cluster_selection_epsilon, leaf, allow_single_cluster)
                selected_clusters.append(epsilon_child)

                for sub_node in bfs_from_cluster_tree(cluster_tree, epsilon_child):
                    if sub_node != epsilon_child:
                        processed.append(sub_node)
        else:
            selected_clusters.append(leaf)

    return set(selected_clusters)


cpdef np.ndarray simplify_hierarchy(np.ndarray condensed_tree, 
                                    np.double_t persistence_threshold): 
    """Remove leaves with persistence below threshold."""
    cdef np.intp_t n_points = condensed_tree['parent'][0]
    cdef np.ndarray cluster_tree = condensed_tree[condensed_tree['child'] >= n_points]
    cdef np.intp_t n_nodes = cluster_tree['child'][-1] + 1

    # track state and changes
    cdef np.ndarray leaf_indicator = np.ones(n_nodes - n_points, dtype=np.bool_)
    leaf_indicator[cluster_tree['parent'] - n_points] = False
    cdef np.ndarray max_births = np.empty(n_nodes - n_points, dtype=np.float32)
    max_births[condensed_tree['parent'] - n_points] = condensed_tree['lambda_val']
    cdef np.ndarray parent_map = np.arange(n_points, n_nodes, dtype=np.int64)
    cdef dict lambda_map = dict()

    # reverse order guarantees children are processed before parents
    cdef float death
    cdef np.intp_t idx, parent, child, sibling_idx
    cdef np.ndarray births, children, node_indices
    for idx in range(cluster_tree['parent'].shape[0] - 1, 0, -2):
        parent = cluster_tree['parent'][idx]
        children = cluster_tree['child'][idx - 1 : idx + 1]
        death = cluster_tree['lambda_val'][idx]
        node_indices = children - n_points
        births = max_births[node_indices]

        # propagate max density so only leaves can fail the persistence threshold
        max_births[parent - n_points] = max(max_births[parent - n_points], births.max())
        if (births.min() - death) >= persistence_threshold:
            continue

        # sibling is the most persistent child
        sibling_idx = np.int64(births[0] <= births[1])
        if leaf_indicator[node_indices[sibling_idx]]:
            leaf_indicator[parent - n_points] = True
        else:
            lambda_map[children[1 - sibling_idx]] = death
        parent_map[node_indices] = parent

    # propagate and relabel for consecutive numbering
    cdef np.ndarray n_skipped = np.zeros(parent_map.shape[0], dtype=np.bool_)
    for idx, parent in enumerate(parent_map):
        parent_map[idx] = parent_map[parent - n_points]
    for idx, parent in enumerate(parent_map):
        n_skipped[idx] = parent != (idx + n_points)
    cdef np.ndarray cumulative_skipped = np.cumsum(n_skipped)
    for idx, parent in enumerate(parent_map):
        offset = cumulative_skipped[parent - n_points - 1] if (parent - n_points) > 0 else 0
        parent_map[idx] = parent - offset

    # apply changes
    cdef np.intp_t size
    cdef np.ndarray keep_mask = np.ones(condensed_tree['parent'].shape[0], dtype=np.bool_)
    for idx, (parent, child, death, size) in enumerate(condensed_tree):
        keep_mask[idx] = not n_skipped[max(child - n_points, 0)]
        if not keep_mask[idx]:
            continue

        condensed_tree['lambda_val'][idx] = lambda_map.get(parent, death)
        condensed_tree['parent'][idx] = parent_map[parent - n_points]
        if child >= n_points:
            condensed_tree['child'][idx] = parent_map[child - n_points]

    return condensed_tree[keep_mask]


cpdef tuple get_clusters(np.ndarray tree, dict stability,
                         cluster_selection_method='eom',
                         allow_single_cluster=False,
                         match_reference_implementation=False,
                         cluster_selection_epsilon=0.0,
                         max_cluster_size=0,
                         cluster_selection_epsilon_max=float('inf')):
    """Given a tree and stability dict, produce the cluster labels
    (and probabilities) for a flat clustering based on the chosen
    cluster selection method.

    Parameters
    ----------
    tree : numpy recarray
        The condensed tree to extract flat clusters from

    stability : dict
        A dictionary mapping cluster_ids to stability values

    cluster_selection_method : string, optional (default 'eom')
        The method of selecting clusters. The default is the
        Excess of Mass algorithm specified by 'eom'. The alternate
        option is 'leaf'.

    allow_single_cluster : boolean, optional (default False)
        Whether to allow a single cluster to be selected by the
        Excess of Mass algorithm.

    match_reference_implementation : boolean, optional (default False)
        Whether to match the reference implementation in how to handle
        certain edge cases.

    cluster_selection_epsilon: float, optional (default 0.0)
        A distance threshold for cluster splits. This is the minimum
        epsilon allowed.

    max_cluster_size: int, optional (default 0)
        The maximum size for clusters located by the EOM clusterer. Can
        be overridden by the cluster_selection_epsilon parameter in
        rare cases.

    cluster_selection_epsilon_max: float, optional (default inf)
        A distance threshold for cluster splits. This is the maximum
        epsilon allowed.

    Returns
    -------
    labels : ndarray (n_samples,)
        An integer array of cluster labels, with -1 denoting noise.

    probabilities : ndarray (n_samples,)
        The cluster membership strength of each sample.

    stabilities : ndarray (n_clusters,)
        The cluster coherence strengths of each cluster.
    """
    cdef list node_list
    cdef np.ndarray cluster_tree
    cdef dict is_cluster
    cdef dict cluster_sizes
    cdef dict node_eps
    cdef float subtree_stability
    cdef np.intp_t node
    cdef np.intp_t sub_node
    cdef np.intp_t cluster
    cdef np.intp_t num_points
    cdef np.ndarray labels
    cdef np.double_t max_lambda
    cdef np.ndarray[np.double_t, ndim=1] deaths
    cdef dict parent_to_children
    cdef dict child_lookup
    cdef np.intp_t ct_root
    cdef np.intp_t _root_size

    # Assume clusters are ordered by numeric id equivalent to
    # a topological sort of the tree; This is valid given the
    # current implementation above, so don't change that ... or
    # if you do, change this accordingly!
    if allow_single_cluster:
        node_list = sorted(stability.keys(), reverse=True)
    else:
        node_list = sorted(stability.keys(), reverse=True)[:-1]
    node_list = [int(n) for n in node_list]
        # (exclude root)

    cluster_tree = tree[tree['child_size'] > 1]
    is_cluster = {cluster: True for cluster in node_list}
    num_points = np.max(tree[tree['child_size'] == 1]['child']) + 1
    max_lambda = np.max(tree['lambda_val'])
    deaths = max_lambdas(tree)

    if max_cluster_size <= 0:
        max_cluster_size = num_points + 1  # Set to a value that will never be triggered
    cluster_sizes = {child: child_size for child, child_size
                 in zip(cluster_tree['child'], cluster_tree['child_size'])}
    node_eps = {child: 1/l for child, l
                 in zip(cluster_tree['child'], cluster_tree['lambda_val'])}

    if cluster_tree.shape[0] > 0:
        parent_to_children = _build_parent_to_children(cluster_tree)
        child_lookup = _build_child_lookup(cluster_tree)
        ct_root = cluster_tree['parent'].min()
    else:
        parent_to_children = {}
        child_lookup = {}
        ct_root = 0

    if allow_single_cluster:
        # Compute cluster size for the root node
        root_children = parent_to_children.get(node_list[-1], [])
        _root_size = 0
        for _rc in root_children:
            _root_size += cluster_sizes.get(_rc, 0)
        cluster_sizes[node_list[-1]] = _root_size
        node_eps[node_list[-1]] = np.max(1.0 / tree['lambda_val'])

    if cluster_selection_method == 'eom':
        for node in node_list:
            subtree_stability = 0
            for _ch in parent_to_children.get(node, []):
                subtree_stability += stability[_ch]
            if subtree_stability > stability[node] or cluster_sizes[node] > max_cluster_size or node_eps[node] > cluster_selection_epsilon_max:
                is_cluster[node] = False
                stability[node] = subtree_stability
            else:
                for sub_node in _bfs_from_dict(parent_to_children, node):
                    if sub_node != node:
                        is_cluster[sub_node] = False

        if cluster_selection_epsilon != 0.0 and cluster_tree.shape[0] > 0:
            eom_clusters = [c for c in is_cluster if is_cluster[c]]
            selected_clusters = []
            # first check if eom_clusters only has root node, which skips epsilon check.
            if (len(eom_clusters) == 1 and eom_clusters[0] == ct_root):
                if allow_single_cluster:
                    selected_clusters = eom_clusters
            else:
                selected_clusters = _epsilon_search_fast(
                    set(eom_clusters), child_lookup, parent_to_children,
                    cluster_selection_epsilon, allow_single_cluster, ct_root)
            for c in is_cluster:
                if c in selected_clusters:
                    is_cluster[c] = True
                else:
                    is_cluster[c] = False

    elif cluster_selection_method == 'leaf':
        if cluster_tree.shape[0] > 0:
            leaves = set(_get_leaves_from_dict(parent_to_children, ct_root))
        else:
            leaves = set()
        if len(leaves) == 0:
            for c in is_cluster:
                is_cluster[c] = False
            is_cluster[tree['parent'].min()] = True

        if cluster_selection_epsilon != 0.0:
            selected_clusters = _epsilon_search_fast(
                leaves, child_lookup, parent_to_children,
                cluster_selection_epsilon, allow_single_cluster, ct_root)
        else:
            selected_clusters = leaves

        for c in is_cluster:
                if c in selected_clusters:
                    is_cluster[c] = True
                else:
                    is_cluster[c] = False
    else:
        raise ValueError('Invalid Cluster Selection Method: %s\n'
                         'Should be one of: "eom", "leaf"\n')

    clusters = set([c for c in is_cluster if is_cluster[c]])
    cluster_map = {c: n for n, c in enumerate(sorted(list(clusters)))}
    reverse_cluster_map = {n: c for c, n in cluster_map.items()}

    labels = do_labelling(tree, clusters, cluster_map,
                          allow_single_cluster, cluster_selection_epsilon,
                          match_reference_implementation)
    probs = get_probabilities(tree, reverse_cluster_map, labels, deaths)
    stabilities = get_stability_scores(labels, clusters, stability, max_lambda)

    return (labels, probs, stabilities)