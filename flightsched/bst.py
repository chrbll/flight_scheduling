"""Runway scheduler: one unbalanced binary search tree per runway.

Key of every node: (start_time, flight_id). Every node also stores end_time and
a reference to the Flight object (the same object the registry stores).

Invariant (I): the intervals [start, end) in one tree never overlap.
Because they do not overlap, sorting by start also sorts by end:
    s1 < s2 < ... < sn   and   e_i <= s_(i+1).
Therefore, for a proposed interval [s, e):
  * among stored flights that start BEFORE s, only the latest one (the
    predecessor) can reach past s -> conflict iff pred.end > s;
  * among stored flights that start AT/AFTER s, only the earliest one (the
    successor) can begin before e -> conflict iff succ.start < e.
Both lookups walk one root-to-leaf path: O(h). h = O(log n) for random
insertion order but h = n - 1 (a linked list) for sorted insertion order,
so the worst case is O(n).

All loops are iterative (no recursion) so a degenerate tree of thousands of
nodes cannot hit Python's recursion limit.
"""


class BSTNode:
    """A tree node."""

    # Fixed attributes: key, end time, flight reference, two children.
    __slots__ = ("key", "end", "flight", "left", "right")

    def __init__(self, key, end, flight):
        # (start_time, flight_id) tuple.
        self.key = key
        # End of occupancy; stored so conflict checks need not open the flight.
        self.end = end
        # The Flight object (shared with the registry).
        self.flight = flight
        # Subtree with smaller keys.
        self.left = None
        # Subtree with larger keys.
        self.right = None

    @property
    def start(self):
        """Start time is the first element of the key."""
        # key = (start, flight_id).
        return self.key[0]


def _fmt_key(key):
    """Short text for a key in TRACE output, e.g. '09:06/BA10079'."""
    # Show only hour:minute and the id to keep trace lines short.
    return f"{key[0].strftime('%H:%M')}/{key[1]}"


class RunwayBST:
    """Unbalanced BST holding the active flights of one runway."""

    def __init__(self, name):
        # Runway name, e.g. 'R1' (used in messages).
        self.name = name
        # Empty tree.
        self.root = None
        # Number of nodes.
        self.size = 0
        # Optional callable(str) for TRACE output.
        self.tracer = None

    def _trace(self, message):
        """Send a TRACE line if tracing is on."""
        # Only when a tracer is installed.
        if self.tracer is not None:
            # Prefix with the runway so lines from different trees are distinguishable.
            self.tracer(f"[bst {self.name}] " + message)

    def __len__(self):
        # len(tree) is the node count.
        return self.size

    # ------------------------------------------------------------------ insert
    def insert(self, flight):
        """Insert flight under key (start, id). Does NOT check overlap (the engine
        checks first). Raises KeyError on an identical key."""
        # Build the key from the flight's current start and id.
        key = (flight.start, flight.flight_id)
        # Create the new leaf.
        node = BSTNode(key, flight.end, flight)
        # Keys visited, for TRACE.
        path = []
        # Empty tree: the new node becomes the root.
        if self.root is None:
            # Root assignment.
            self.root = node
        # Otherwise walk down to the correct empty child position.
        else:
            # Start at the root.
            cur = self.root
            # Loop until we attach the node.
            while True:
                # Record the visited key.
                path.append(_fmt_key(cur.key))
                # Identical (start, id) means the same flight twice.
                if key == cur.key:
                    # Refuse duplicates.
                    raise KeyError(f"key {key} already in {self.name}")
                # Smaller keys go left.
                if key < cur.key:
                    # Free left slot -> attach here.
                    if cur.left is None:
                        # Attach as left child.
                        cur.left = node
                        # Done.
                        break
                    # Otherwise keep descending left.
                    cur = cur.left
                # Larger keys go right.
                else:
                    # Free right slot -> attach here.
                    if cur.right is None:
                        # Attach as right child.
                        cur.right = node
                        # Done.
                        break
                    # Otherwise keep descending right.
                    cur = cur.right
        # One more node.
        self.size += 1
        # TRACE: show the path taken; its length is the depth of the new node.
        self._trace(f"insert {_fmt_key(key)} path={' > '.join(path) or '(root)'} depth={len(path)}")

    # ------------------------------------------------------------------ search
    def search(self, key):
        """Return the node with exactly this key, or None."""
        # Start at the root.
        cur = self.root
        # Keys visited, for TRACE.
        path = []
        # Descend until found or fallen off the tree.
        while cur is not None:
            # Record the visited key.
            path.append(_fmt_key(cur.key))
            # Exact match.
            if key == cur.key:
                # Stop here.
                break
            # Go left for smaller keys, right for larger keys.
            cur = cur.left if key < cur.key else cur.right
        # TRACE the path and the result.
        self._trace(f"search {_fmt_key(key)} path={' > '.join(path)} -> {'found' if cur else 'missing'}")
        # The node, or None when the loop ran off the tree.
        return cur

    # ------------------------------------------------------------------ delete
    def delete(self, key):
        """Remove the node with this key and return its flight. Raises KeyError if absent.

        Cases:
          0 or 1 child  -> splice the node out (parent points to the only child).
          2 children    -> copy the in-order successor (minimum of the right
                           subtree) into this node, then splice the successor
                           out; the successor has no left child, so that is case 0/1.
        """
        # Parent of the current node (None for the root).
        parent = None
        # Start at the root.
        cur = self.root
        # Find the node and its parent.
        while cur is not None and cur.key != key:
            # Remember the parent before descending.
            parent = cur
            # Descend left or right.
            cur = cur.left if key < cur.key else cur.right
        # Not found.
        if cur is None:
            # Signal the missing key.
            raise KeyError(f"key {key} not in {self.name}")
        # The flight that leaves the tree (saved before any payload copy).
        removed = cur.flight
        # Two-children case.
        if cur.left is not None and cur.right is not None:
            # Successor search starts in the right subtree.
            succ_parent = cur
            # Right child first.
            succ = cur.right
            # Minimum of the right subtree = leftmost node.
            while succ.left is not None:
                # Track the successor's parent.
                succ_parent = succ
                # Keep going left.
                succ = succ.left
            # TRACE which successor replaces the deleted key.
            self._trace(f"delete {_fmt_key(key)}: two children, successor {_fmt_key(succ.key)} moves up")
            # Copy the successor's key, end and flight into the current node.
            cur.key, cur.end, cur.flight = succ.key, succ.end, succ.flight
            # Now the successor node itself must be removed.
            target, parent = succ, succ_parent
        # Zero- or one-child case: the node itself is removed.
        else:
            # TRACE the simple case.
            self._trace(f"delete {_fmt_key(key)}: {'leaf' if cur.left is None and cur.right is None else 'one child'}")
            # The node to splice out.
            target = cur
        # The target has at most one child; find it (may be None).
        child = target.left if target.left is not None else target.right
        # The target was the root (only possible in the 0/1-child case).
        if parent is None:
            # The child becomes the new root.
            self.root = child
        # The target is its parent's left child.
        elif parent.left is target:
            # Parent now points past the target.
            parent.left = child
        # The target is its parent's right child.
        else:
            # Parent now points past the target.
            parent.right = child
        # One node fewer.
        self.size -= 1
        # Return the flight that left the tree.
        return removed

    # ------------------------------------------------- predecessor / successor
    def predecessor(self, key):
        """Node with the largest key strictly smaller than key (key need not be in the tree)."""
        # Best candidate so far.
        best = None
        # Start at the root.
        cur = self.root
        # Visited keys, for TRACE.
        path = []
        # One root-to-leaf walk: O(h).
        while cur is not None:
            # Record the visited key.
            path.append(_fmt_key(cur.key))
            # cur is smaller: it is a candidate; a larger candidate can only be on the right.
            if cur.key < key:
                # Better (larger) candidate than any seen so far.
                best = cur
                # Look for an even larger one that is still < key.
                cur = cur.right
            # cur is not smaller: the answer lies in the left subtree.
            else:
                # Go left.
                cur = cur.left
        # TRACE the walk and the answer.
        self._trace(f"predecessor of {_fmt_key(key)} path={' > '.join(path)} -> "
                    f"{_fmt_key(best.key) if best else 'none'}")
        # None if every key is >= key.
        return best

    def successor(self, key):
        """Node with the smallest key strictly larger than key (key need not be in the tree)."""
        # Best candidate so far.
        best = None
        # Start at the root.
        cur = self.root
        # Visited keys, for TRACE.
        path = []
        # One root-to-leaf walk: O(h).
        while cur is not None:
            # Record the visited key.
            path.append(_fmt_key(cur.key))
            # cur is larger: candidate; a smaller candidate can only be on the left.
            if cur.key > key:
                # Better (smaller) candidate.
                best = cur
                # Look for a smaller one that is still > key.
                cur = cur.left
            # cur is not larger: the answer lies in the right subtree.
            else:
                # Go right.
                cur = cur.right
        # TRACE the walk and the answer.
        self._trace(f"successor of {_fmt_key(key)} path={' > '.join(path)} -> "
                    f"{_fmt_key(best.key) if best else 'none'}")
        # None if every key is <= key.
        return best

    # ------------------------------------------------------------- traversals
    def inorder(self):
        """All nodes in increasing key order (iterative in-order traversal)."""
        # Output list.
        out = []
        # Explicit stack replaces recursion.
        stack = []
        # Start at the root.
        cur = self.root
        # Continue while there is a node to descend from or a node waiting on the stack.
        while stack or cur is not None:
            # Push the whole left spine.
            while cur is not None:
                # Save the node to visit after its left subtree.
                stack.append(cur)
                # Go left.
                cur = cur.left
            # Smallest unvisited node.
            cur = stack.pop()
            # Visit it.
            out.append(cur)
            # Then traverse its right subtree.
            cur = cur.right
        # Sorted list of nodes.
        return out

    def range_search(self, lo, hi):
        """Nodes whose START lies in [lo, hi), in order. O(h + k) for k results."""
        # Output list.
        out = []
        # Explicit stack.
        stack = []
        # Start at the root.
        cur = self.root
        # Pruned in-order traversal.
        while stack or cur is not None:
            # Push the left spine, but stop descending left when the node starts before lo:
            # its whole left subtree starts even earlier, so it cannot be in range.
            while cur is not None:
                # Save the node.
                stack.append(cur)
                # Descend left only if smaller starts could still be >= lo.
                cur = cur.left if cur.start >= lo else None
            # Next node in key order.
            cur = stack.pop()
            # In-order visits increase, so once start >= hi nothing later can qualify.
            if cur.start >= hi:
                # Stop the whole traversal early.
                break
            # Keep nodes inside [lo, hi).
            if cur.start >= lo:
                # Record the node.
                out.append(cur)
            # Continue with the right subtree.
            cur = cur.right
        # TRACE the range and how many nodes it contained.
        self._trace(f"range [{lo.strftime('%H:%M')}, {hi.strftime('%H:%M')}) -> {len(out)} node(s)")
        # Matching nodes.
        return out

    def height(self):
        """Edges on the longest root-to-leaf path (-1 for an empty tree)."""
        # Empty tree has height -1 by convention.
        if self.root is None:
            # Convention.
            return -1
        # Stack of (node, depth) pairs for an iterative depth-first walk.
        stack = [(self.root, 0)]
        # Deepest depth seen.
        best = 0
        # Process nodes until none remain.
        while stack:
            # Take one node.
            node, depth = stack.pop()
            # Track the maximum depth.
            best = max(best, depth)
            # Children are one level deeper.
            for child in (node.left, node.right):
                # Skip missing children.
                if child is not None:
                    # Schedule the child.
                    stack.append((child, depth + 1))
        # Height of the tree.
        return best

    # -------------------------------------------------------- conflict checks
    def find_conflicts(self, start, end):
        """Check [start, end) against this conflict-free tree.

        Returns (conflicts, pred, succ):
          pred      - latest flight starting strictly before start
          succ      - earliest flight starting at or after start
          conflicts - every stored node overlapping [start, end)
        """
        # ('' sorts before every real id) so keys < probe are exactly 'start < start'.
        probe = (start, "")
        # Latest flight that starts before 'start'.
        pred = self.predecessor(probe)
        # Earliest flight that starts at or after 'start'.
        succ = self.successor(probe)
        # Conflicts found.
        conflicts = []
        # By invariant (I) only pred can overlap from the left.
        if pred is not None and pred.end > start:
            # pred is still on the runway when the new flight wants to start.
            conflicts.append(pred)
        # succ overlaps iff it begins before the new flight ends; if it does,
        # every flight starting in [start, end) overlaps, so collect them all.
        if succ is not None and succ.start < end:
            # All flights starting inside the proposed interval.
            conflicts.extend(self.range_search(start, end))
        # TRACE the neighbours and the verdict (useful in the interview).
        self._trace(f"check [{start.strftime('%H:%M')}, {end.strftime('%H:%M')}): "
                    f"pred={_fmt_key(pred.key) + '..' + pred.end.strftime('%H:%M') if pred else 'none'} "
                    f"succ={_fmt_key(succ.key) if succ else 'none'} -> "
                    f"{'CONFLICT ' + ','.join(n.key[1] for n in conflicts) if conflicts else 'free'}")
        # Report everything.
        return conflicts, pred, succ

    def is_free(self, start, end):
        """Fast O(h) yes/no version of find_conflicts (does not list the conflicts)."""
        # Same probe key as above.
        probe = (start, "")
        # Neighbour on the left.
        pred = self.predecessor(probe)
        # Left neighbour still occupying the runway at 'start' -> not free.
        if pred is not None and pred.end > start:
            # Conflict on the left.
            return False
        # Neighbour on the right.
        succ = self.successor(probe)
        # Free unless the right neighbour starts before 'end'.
        return succ is None or succ.start >= end

    def check_invariant(self):
        """Return a list of problems (empty if keys are sorted and intervals disjoint)."""
        # Problems found.
        problems = []
        # Previously visited node in key order.
        prev = None
        # Nodes counted during the traversal.
        count = 0
        # Visit all nodes in sorted order.
        for node in self.inorder():
            # Count this node.
            count += 1
            # The stored key must match the flight's current state.
            if node.key != (node.flight.start, node.flight.flight_id) or node.end != node.flight.end:
                # Stale node: flight was changed without re-keying.
                problems.append(f"{self.name}: node {node.key[1]} out of sync with its flight")
            # Consecutive keys must increase.
            if prev is not None and not prev.key < node.key:
                # BST order violated.
                problems.append(f"{self.name}: keys out of order at {node.key[1]}")
            # Consecutive intervals must not overlap.
            if prev is not None and prev.end > node.start:
                # Overlap violates invariant (I).
                problems.append(f"{self.name}: {prev.key[1]} overlaps {node.key[1]}")
            # Advance.
            prev = node
        # The size field must equal the number of nodes actually reachable.
        if count != self.size:
            # size field is wrong.
            problems.append(f"{self.name}: size field {self.size} != node count {count}")
        # Empty list means the tree is healthy.
        return problems
