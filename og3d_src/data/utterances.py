
def is_explicitly_view_dependent(tokens):
    """
    判断文本描述是否包含明确的视角依赖词（前/后/左/右等）。
    这些描述通常需要结合观察者视角来理解。

    :return: 布尔值，True 表示包含视角依赖词
    """
    target_words = {'front', 'behind', 'back', 'right', 'left', 'facing', 'leftmost', 'rightmost',
                    'looking', 'across'}
    for token in tokens:
        if token in target_words:
            return True
    return False
