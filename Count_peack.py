values: list[int] = [8, 10.7, 17.1, 11.2, 13.5, 9.9, 14.9, 9.4, 9.4, 3.1, 12.7]


def count_peack(data: list[int]):
    count = 0
    for i  in range(1, len(data) - 1):
        
        if data[i] == data[i-1] or data[i] == data[i+1]:
            continue
        if ((data[i] > data[i + 1] and data[i] > data[i + 2]) or  (data[i] < data[i - 1] and data[i] < data [i - 2])):
            print(data[i])
            count += 1
    return count

print(f"total de picos : {count_peack(values)}")
