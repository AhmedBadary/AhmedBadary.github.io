---
layout: NotesPage
title: Function Calls and the Stack (x86)
permalink: /work_files/dev/cs/x86_calls
prevLink: /work_files/dev/cs.html
---

## The Stack
{: #content1}

1. **Memory Layout:**{: style="color: SteelBlue"}{: .bodyContents1 #bodyContents11}  
    ![img](/main_files/web_dev/images/stack1.png){: width="40%"}  
2. **Stack Frames:**{: style="color: SteelBlue"}{: .bodyContents1 #bodyContents12}  
    * Function calls push new stack frames onto the stack.  
    * A __stack frame__ includes space for all the local variables used by that function, and other book-keeping information used by the compiler for this function invocation.  
    * On Intel (x86) machines, the stack grows down.  
        > This means that the stack grows towards smaller memory addresses.  

    ![img](/main_files/web_dev/images/fc2.png){: width="80%"}  
3. **Registers:**{: style="color: SteelBlue"}{: .bodyContents1 #bodyContents13}  
    * __Stack Pointer (SP)__: a special register that points to the beginning of the current stack frame.  
        Thus, the stack extends from the address given in the SP until the end of memory, and pushing a new frame on the stack involves subtracting the length of that frame from SP.  
    * __Frame (Base) Pointer (FP / BP)__: marks a fixed place in the current frame, so that arguments and local variables sit at constant offsets from it.  
    * __Instruction Pointer (IP)__: points to the next machine instruction to execute.  
        For most machine instructions, the machine reads the instruction pointed to by IP, executes that instruction, and then increments the IP.  

***

## Function Calls
{: #content2}

1. **The Call:**{: style="color: SteelBlue"}{: .bodyContents2 #bodyContents21}  
    Function calls cause the IP to be updated differently: the current value of IP is pushed onto the stack (this will be called the __return address__), and the program then jumps to the beginning of the function to be called.  
    ![img](/main_files/web_dev/images/fc1.png){: width="80%"}  
2. **The Prologue:**{: style="color: SteelBlue"}{: .bodyContents2 #bodyContents22}  
    The compiler inserts a __function prologue__ (some automatically generated code) into each function, so it is the first thing to be executed when the function is called.  
    The prologue pushes the caller's FP onto the stack, sets FP to the current SP, and allocates stack space for local variables by decrementing the SP by some appropriate amount.  
3. **The Return:**{: style="color: SteelBlue"}{: .bodyContents2 #bodyContents23}  
    When the function returns, the old FP and return address are retrieved from the stack, and the stack frame is popped from the stack (by restoring the old FP value).  
    Execution continues from the return address.  
    > This is why overwriting the saved return address (a stack buffer overflow) hands control to an attacker. See [Making C Safe](/work_files/dev/cs/racs#content4).  
