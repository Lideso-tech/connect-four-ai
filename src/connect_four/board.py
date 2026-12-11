def create_board():
    board = []
    for i in range(6):
        row = [0, 0, 0, 0, 0, 0, 0]
        board.append(row)
    return board


def print_board(board):
    for row in board:
        for cell in row:
            if cell == 0:
                print(".", end=" ")
            elif cell == 1:
                print("X", end=" ")
            else:
                print("O", end=" ")
        print()
    for i in range(7):
        print(i, end=" ")
    print()

if __name__ == "__main__":
    b = create_board()
    b[5][3] = 1
    b[5][2] = 2
    print_board(b)