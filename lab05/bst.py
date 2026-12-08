#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Переносимая реализация бинарного дерева поиска (BST) для ЛР 5 и ДЗ 2.

Операции insert, search, delete, height и size реализованы итеративно,
чтобы дерево корректно работало без RecursionError даже при вырождении
в цепочку из тысяч узлов на упорядоченных данных.
Обходы in_order, pre_order и post_order выполнены рекурсивно,
level_order — итеративно через очередь collections.deque (по КИМ-05).
"""
from __future__ import annotations

from collections import deque


class Node:
    """Узел BST: ключ и ссылки на левое и правое поддеревья."""

    __slots__ = ("key", "left", "right")

    def __init__(self, key: int) -> None:
        self.key = key
        self.left: Node | None = None
        self.right: Node | None = None


class BST:
    """Бинарное дерево поиска без дубликатов ключей.

    Инвариант: для каждого узла все ключи его левого поддерева строго меньше
    key, все ключи правого поддерева — строго больше key.

    Сложность операций через высоту дерева h (⌊log₂ n⌋ <= h <= n - 1):
    - insert, search, delete: O(h) по времени, O(1) по доп. памяти;
      на случайных данных h = Θ(log n), в худшем случае (цепочка) h = n - 1;
    - обходы (in_order, pre_order, post_order, level_order), height, size:
      Θ(n) по времени.
    """

    def __init__(self) -> None:
        self.root: Node | None = None

    def insert(self, key: int) -> None:
        """Вставка ключа; повторная вставка существующего ключа игнорируется."""
        if self.root is None:
            self.root = Node(key)
            return

        cur = self.root
        while True:
            if key < cur.key:
                if cur.left is None:
                    cur.left = Node(key)
                    return
                cur = cur.left
            elif key > cur.key:
                if cur.right is None:
                    cur.right = Node(key)
                    return
                cur = cur.right
            else:
                return

    def search(self, key: int) -> bool:
        """Возвращает True, если ключ есть в дереве, иначе False."""
        cur = self.root
        while cur is not None:
            if key == cur.key:
                return True
            if key < cur.key:
                cur = cur.left
            else:
                cur = cur.right
        return False

    def delete(self, key: int) -> None:
        """Удаление ключа с обработкой всех трёх случаев.

        1) лист — отцепляется от родителя;
        2) один ребёнок — узел заменяется своим единственным ребёнком;
        3) два ребёнка — ключ заменяется преемником (минимум правого поддерева),
           а сам преемник (у которого нет левого ребёнка) удаляется за один шаг.
        Отсутствующий ключ игнорируется.
        """
        parent: Node | None = None
        cur = self.root
        while cur is not None and cur.key != key:
            parent = cur
            if key < cur.key:
                cur = cur.left
            else:
                cur = cur.right

        if cur is None:
            return

        # Случай 3: два ребёнка — ищем преемника (минимум правого поддерева).
        if cur.left is not None and cur.right is not None:
            succ_parent = cur
            succ = cur.right
            while succ.left is not None:
                succ_parent = succ
                succ = succ.left
            cur.key = succ.key
            # У преемника гарантированно нет левого ребёнка (иначе минимум левее).
            if succ_parent is cur:
                succ_parent.right = succ.right
            else:
                succ_parent.left = succ.right
            return

        # Случаи 1 и 2: ноль или один ребёнок.
        child = cur.left if cur.left is not None else cur.right
        if parent is None:
            self.root = child
        elif parent.left is cur:
            parent.left = child
        else:
            parent.right = child

    # -- Обходы --------------------------------------------------------------

    def in_order(self) -> list[int]:
        """Симметричный обход (лево — узел — право): рекурсивно."""
        out: list[int] = []

        def _walk(node: Node | None) -> None:
            if node is None:
                return
            _walk(node.left)
            out.append(node.key)
            _walk(node.right)

        _walk(self.root)
        return out

    def pre_order(self) -> list[int]:
        """Прямой обход (узел — лево — право): рекурсивно."""
        out: list[int] = []

        def _walk(node: Node | None) -> None:
            if node is None:
                return
            out.append(node.key)
            _walk(node.left)
            _walk(node.right)

        _walk(self.root)
        return out

    def post_order(self) -> list[int]:
        """Обратный обход (лево — право — узел): рекурсивно."""
        out: list[int] = []

        def _walk(node: Node | None) -> None:
            if node is None:
                return
            _walk(node.left)
            _walk(node.right)
            out.append(node.key)

        _walk(self.root)
        return out

    def level_order(self) -> list[int]:
        """Обход в ширину по уровням: итеративно через очередь (deque)."""
        if self.root is None:
            return []
        out: list[int] = []
        queue: deque[Node] = deque([self.root])
        while queue:
            node = queue.popleft()
            out.append(node.key)
            if node.left is not None:
                queue.append(node.left)
            if node.right is not None:
                queue.append(node.right)
        return out

    # -- Характеристики дерева ----------------------------------------------

    def height(self) -> int:
        """Высота дерева: число рёбер на самом длинном пути от корня.

        Пустое дерево имеет высоту -1, дерево из одного узла — 0.
        Вычисляется итеративно, чтобы не переполнять стек на вырожденных деревьях.
        """
        if self.root is None:
            return -1
        max_depth = 0
        stack: list[tuple[Node, int]] = [(self.root, 0)]
        while stack:
            node, depth = stack.pop()
            if depth > max_depth:
                max_depth = depth
            if node.left is not None:
                stack.append((node.left, depth + 1))
            if node.right is not None:
                stack.append((node.right, depth + 1))
        return max_depth

    def size(self) -> int:
        """Число узлов в дереве (вычисляется итеративно)."""
        if self.root is None:
            return 0
        count = 0
        stack: list[Node] = [self.root]
        while stack:
            node = stack.pop()
            count += 1
            if node.left is not None:
                stack.append(node.left)
            if node.right is not None:
                stack.append(node.right)
        return count


def is_valid_bst(tree: BST) -> bool:
    """Строгая проверка инварианта BST рекурсией с границами (low, high).

    Проверяет глобальное условие для всех потомков, а не только непосредственных
    детей (в отличие от ошибочной локальной проверки).
    """

    def _check(node: Node | None, low: int | None, high: int | None) -> bool:
        if node is None:
            return True
        if low is not None and node.key <= low:
            return False
        if high is not None and node.key >= high:
            return False
        return _check(node.left, low, node.key) and _check(node.right, node.key, high)

    return _check(tree.root, None, None)
