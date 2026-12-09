function intImg = createIntImg(img)
% Exact for nonnegative integer ignore masks with cumulative sums below 2^53.
intImg = cumsum(cumsum(img,1),2);
end
