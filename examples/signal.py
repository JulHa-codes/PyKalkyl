def waveform(t):
    return sin(t) + 0.25 * cos(6 * t)


t = linspace(0, 12, 1000)
y = waveform(t)
A = array([[3.0, 1.0], [1.0, 2.0]])
solution = linsolve(A, array([9.0, 8.0]))
print("Solution:", solution)

figure(1)
plot(t, y)
xlabel("Time (s)")
ylabel("Amplitude")
title("Example signal")
