
import numpy as np
import matplotlib.pyplot as plt

def plot_superellipse(n_values):
    # x 범위를 0부터 1까지 설정 (실수 범위에서 정의되도록 함)
    x = np.linspace(0, 1, 400)
    
    plt.figure(figsize=(8, 8))
    
    for n in n_values:
        # f(x) = (1 - x^n)^(1/n) 계산
        y = (1 - x**n)**(1/n)
        plt.plot(x, y, label=f'n = {n}')
    
    # 그래프 스타일 설정
    plt.title(r'$f(x) = (1 - x^n)^{1/n}$ Graph', fontsize=15)
    plt.xlabel('x', fontsize=12)
    plt.ylabel('f(x)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.axhline(0, color='black', lw=1)
    plt.axvline(0, color='black', lw=1)
    plt.legend()
    plt.axis('equal') # 가로세로 비율을 동일하게 설정
    plt.xlim(-0.1, 1.1)
    plt.ylim(-0.1, 1.1)
    
    plt.show()

# 확인하고 싶은 n 값들을 리스트로 넣으세요.
n_list = [0.5, 1, 2, 5, 10, 50000000000000]
plot_superellipse(n_list)